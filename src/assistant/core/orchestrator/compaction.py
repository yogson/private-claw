"""
Component ID: CMP_CORE_CHAT_COMPACTION

Chat compaction service for token-limited session summarization.

Uses a cheaper LLM (claude-haiku-4-5 by default) to summarize chat history
when session token usage exceeds a configurable threshold.

The summary is rolling: the summarizer gets the current summary of the session plus
the turns being compacted and returns one updated summary that supersedes the old one.
Tool calls and results reach it as truncated text (name, key arguments, result head),
so identifiers such as PR numbers, commit hashes and paths survive compaction.
"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import structlog
from pydantic_ai import Agent

from assistant.agent.interfaces import LLMMessage

logger = structlog.get_logger(__name__)

# Section headings of the default prompt. A custom ``compaction_prompt`` without them
# gets a startup warning: it overrides the structured default.
SUMMARY_SECTIONS: tuple[str, ...] = (
    "Language and conventions",
    "Active work",
    "Done since last summary",
    "Decisions and user rules",
    "Waiting on user",
    "Open questions and risks",
    "Key facts",
)

SUMMARIZER_PROMPT = f"""\
You maintain the rolling summary of a long chat between a user and an AI assistant \
that works through tools (GitHub, shell, sub-agent delegation, files, memory). Older \
turns are removed from the chat and only your summary replaces them, so the assistant \
continues the work from your summary alone.

You get the current summary (the state before the new turns; may be empty) and the \
new turns being removed. Return ONE updated summary that replaces the current one: \
merge the new turns into it, do not append a separate summary of the new turns.

Use exactly these sections, in this order, as Markdown headings ("## <name>"). Write \
"- none" under a section that has nothing in it.

## {SUMMARY_SECTIONS[0]}
First bullet: "Reply to the user in <language>" (the language the user writes in). \
Then conventions to keep (tone, formats, naming, how the user wants reports).

## {SUMMARY_SECTIONS[1]}
One bullet per open task, PR, issue, branch or delegated sub-agent task: its exact \
identifier (e.g. #123, PR #45, branch name, task id dlg-...), what it is, and its \
current status with the date of the last evidence.

## {SUMMARY_SECTIONS[2]}
What was finished in the new turns (and in the current summary's list if still \
relevant): merged PRs, closed issues, commits (hashes), files written (paths), \
completed sub-agent tasks (ids) and their outcome.

## {SUMMARY_SECTIONS[3]}
Decisions taken and standing rules or preferences the user gave, with their ids \
(e.g. D15.12) where they have one.

## {SUMMARY_SECTIONS[4]}
Questions the assistant asked the user that are still unanswered, quoted briefly, and \
what is blocked on them.

## {SUMMARY_SECTIONS[5]}
Unresolved problems, risks, failures and preconditions (e.g. deploy prerequisites).

## {SUMMARY_SECTIONS[6]}
Paths, config keys and values, URLs, versions, names and other facts needed later.

Rules:
- Update statuses from the new turns: a merged PR, a finished task or an answered \
question moves out of "{SUMMARY_SECTIONS[1]}" / "{SUMMARY_SECTIONS[4]}".
- Delete items that are closed, obsolete or superseded. Never keep "in progress", \
"running" or "waiting for" for an item unless the new turns show it is still so; if \
its state is unknown, say "status unknown, last seen <date>; verify".
- Preserve exact identifiers verbatim: issue/PR numbers, commit hashes, task ids, \
branch names, file paths, decision ids, config values.
- A turn marked "[Turn interrupted ...]" got no reply: its request was not completed.
- Write the whole summary in the conversation's language: the language the user \
writes in (e.g. Russian), even when these instructions, tool output, GitHub texts or \
the current summary are in English. Keep identifiers, code and quotes as they are.
- Do not copy the bracketed harness header lines of the current summary \
("[Session summary, ...]", "[System Context Summary]", "[Session Compacted ...]"); \
the harness adds them.
- Be dense: bullets, no narrative, no greetings.\
"""

# Tool context in the summarizer input. Characters, not tokens; deterministic.
# Max chars of one tool call's rendered arguments, and of one argument value in it.
TOOL_ARGS_MAX_CHARS = 300
TOOL_ARG_VALUE_MAX_CHARS = 200
# Max chars of one tool result kept (its head); the rest is replaced by a marker.
TOOL_RESULT_MAX_CHARS = 800
# Max total chars of tool arguments + results in one compaction's input. Over it, the
# oldest tool calls/results are shown by name only, so the newest keep their detail.
TOOL_CONTEXT_MAX_CHARS = 120_000

DELEGATION_COMPLETED_MARKER = "[[DELEGATION_COMPLETED]]"
# Keys of a delegation completion payload that are bulky noise for the summary (the
# sub-agent's token usage with per-iteration blocks, the internal parent turn id).
_DELEGATION_NOISE_KEYS = frozenset({"usage", "parent_turn_id"})


class SummaryTruncatedError(Exception):
    """The summarizer hit its output limit (``max_tokens``): the summary is cut off.

    A truncated rolling summary would supersede the previous one and lose its last
    sections, so it is treated as a summarizer failure.
    """


class ChatCompactionService:
    """Summarizes chat history using a lightweight LLM agent."""

    def __init__(self, model_id: str, max_tokens: int = 2048, prompt: str = "") -> None:
        custom = prompt.strip()
        if custom:
            missing = [s for s in SUMMARY_SECTIONS if s.lower() not in custom.lower()]
            if missing:
                logger.warning(
                    "compaction.custom_prompt_unstructured",
                    hint=(
                        "compaction.compaction_prompt overrides the built-in rolling "
                        "structured summary prompt and lacks its sections; remove it to "
                        "use the default"
                    ),
                    missing_sections=missing,
                )
        effective_prompt = custom or SUMMARIZER_PROMPT
        self._agent: Agent[object, str] = Agent(
            f"anthropic:{model_id}",
            system_prompt=effective_prompt,
            output_type=str,
        )
        self._max_tokens = max_tokens

    async def summarize(
        self,
        messages: list[LLMMessage],
        trace_id: str,
        now: datetime | None = None,
        previous_summaries: Sequence[str] = (),
    ) -> str:
        """Generate the updated rolling summary.

        Args:
            messages: The history being compacted (the new turns).
            trace_id: Correlation ID for observability.
            now: Current time (defaults to now, UTC). Given to the summarizer so it
                does not guess "today"; it is sent with the input, not the system
                prompt, so it also applies to a custom ``compaction_prompt``.
            previous_summaries: The session's current summaries (oldest→newest): one
                rolling summary, or several legacy ones to merge. Empty on the first
                compaction.

        Returns:
            One summary that supersedes ``previous_summaries``.

        Raises:
            SummaryTruncatedError: The summary stopped at the output length limit.
        """
        formatted = self._format_for_summary(messages)
        current = (now or datetime.now(UTC)).astimezone(UTC)
        prompt = build_summarizer_input(formatted, previous_summaries, current)
        logger.info(
            "compaction.summarize_start",
            trace_id=trace_id,
            message_count=len(messages),
            previous_summaries=len(previous_summaries),
            input_chars=len(prompt),
        )
        result = await self._agent.run(prompt, model_settings={"max_tokens": self._max_tokens})
        # pydantic-ai normalizes Anthropic stop_reason "max_tokens" to "length".
        if result.response.finish_reason == "length":
            raise SummaryTruncatedError(
                f"summary cut off at max_tokens={self._max_tokens}; "
                "raise compaction.summarizer_max_tokens"
            )
        summary = result.output
        logger.info(
            "compaction.summarize_complete",
            trace_id=trace_id,
            summary_chars=len(summary),
        )
        return summary

    @staticmethod
    def _format_for_summary(messages: list[LLMMessage]) -> str:
        """Format LLM messages into a text representation for the summarizer.

        Tool calls show the tool name and truncated key arguments, tool results a
        truncated head; ``TOOL_CONTEXT_MAX_CHARS`` bounds their total, keeping the
        newest in detail. Deterministic for the same input.
        """
        tool_budget = _ToolContextBudget(messages)
        parts: list[str] = []
        for msg in messages:
            role = msg.role.value.upper()
            content = msg.content or ""
            if msg.content_blocks:
                block_texts: list[str] = []
                for block in msg.content_blocks:
                    if not isinstance(block, dict):
                        continue
                    block_type = block.get("type")
                    if block_type == "text":
                        block_texts.append(_clean_text(str(block.get("text", ""))))
                    elif block_type in ("tool_use", "tool_result"):
                        block_texts.append(tool_budget.render(block))
                if block_texts:
                    content = "\n".join(block_texts)
            else:
                content = _clean_text(content)
            if content.strip():
                parts.append(f"{role}: {content.strip()}")
        return "\n\n".join(parts)


def build_summarizer_input(
    formatted_turns: str, previous_summaries: Sequence[str], now: datetime
) -> str:
    """The summarizer's user message: date, current summary, the new turns."""
    current = now.astimezone(UTC)
    summaries = [s.strip() for s in previous_summaries if s and s.strip()]
    if not summaries:
        previous = "(none: this is the first compaction of the session)"
    elif len(summaries) == 1:
        previous = summaries[0]
    else:
        previous = (
            f"(The session has {len(summaries)} older summaries, oldest first; merge them "
            "and the new turns into one summary. Later summaries and the new turns win "
            "over earlier ones.)\n\n"
            + "\n\n".join(
                f"--- Summary {index} of {len(summaries)} ---\n{text}"
                for index, text in enumerate(summaries, start=1)
            )
        )
    return (
        f"[Current date and time: {current.strftime('%Y-%m-%d %H:%M')} UTC. "
        "Use it for any date you mention; do not guess the date.]\n\n"
        "Return one updated summary that replaces the current summary below: merge the "
        "new turns into it, update or drop items they changed or closed, keep exact "
        "identifiers, and write it in the language the user writes in.\n\n"
        f"<current_summary>\n{previous}\n</current_summary>\n\n"
        f"<new_turns>\n{formatted_turns}\n</new_turns>"
    )


def _truncate(text: str, limit: int) -> str:
    """Head of ``text`` within ``limit`` chars plus a marker with the cut length."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}…[truncated {len(text) - limit} chars]"


def _compact_json(value: Any) -> str:
    """Compact JSON (non-ASCII kept readable); plain strings as they are."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _format_tool_args(args: Any) -> str:
    """``key=value`` pairs, each value and the whole truncated."""
    if isinstance(args, dict):
        text = ", ".join(
            f"{key}={_truncate(_compact_json(value), TOOL_ARG_VALUE_MAX_CHARS)}"
            for key, value in args.items()
        )
    elif args in (None, ""):
        text = ""
    else:
        text = _truncate(_compact_json(args), TOOL_ARG_VALUE_MAX_CHARS)
    return _truncate(text, TOOL_ARGS_MAX_CHARS)


def _format_tool_result(content: Any) -> str:
    """The result as readable text: tool results are stored as JSON strings."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            return _truncate(content, TOOL_RESULT_MAX_CHARS)
    return _truncate(_compact_json(content), TOOL_RESULT_MAX_CHARS)


def _clean_text(text: str) -> str:
    """Strip bulky noise from message text (delegation completion usage blocks)."""
    if not text.startswith(DELEGATION_COMPLETED_MARKER):
        return text
    head, _, body = text.partition("\n")
    try:
        payload = json.loads(body)
    except ValueError:
        return text
    if not isinstance(payload, dict):
        return text
    kept = {k: v for k, v in payload.items() if k not in _DELEGATION_NOISE_KEYS}
    return f"{head}\n{_compact_json(kept)}"


def _tool_detail(block: dict[str, Any]) -> tuple[str, str]:
    """(name-only form, detailed form) of a tool_use / tool_result block."""
    if block.get("type") == "tool_use":
        name = str(block.get("name") or "?")
        args = _format_tool_args(block.get("input"))
        return f"[Tool call: {name}]", f"[Tool call: {name}({args})]"
    name = str(block.get("tool_name") or "?")
    status = "error" if block.get("is_error") else "result"
    short = f"[Tool {status} for {name}]"
    result = _format_tool_result(block.get("content", ""))
    if not result:
        return short, short
    return short, f"[Tool {status} for {name}: {result}]"


class _ToolContextBudget:
    """Picks which tool blocks are shown in detail within ``TOOL_CONTEXT_MAX_CHARS``.

    Walks the blocks newest to oldest and gives each its detailed form while the
    budget lasts; the rest (older) are rendered by name only. Blocks are keyed by
    identity, so ``render`` must get the same dict objects as the constructor.
    """

    def __init__(self, messages: list[LLMMessage]) -> None:
        blocks = [
            block
            for msg in messages
            for block in msg.content_blocks or []
            if isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result")
        ]
        self._rendered: dict[int, str] = {}
        remaining = TOOL_CONTEXT_MAX_CHARS
        exhausted = False
        for block in reversed(blocks):
            short, detailed = _tool_detail(block)
            if not exhausted and len(detailed) <= remaining:
                remaining -= len(detailed)
                self._rendered[id(block)] = detailed
            else:
                # Once one block does not fit, all older ones are name-only too, so the
                # detail is a contiguous recent window rather than scattered blocks.
                exhausted = True
                self._rendered[id(block)] = short

    def render(self, block: dict[str, Any]) -> str:
        return self._rendered.get(id(block)) or _tool_detail(block)[0]
