"""
Component ID: CMP_PROVIDER_PYDANTIC_AI_AGENT

Pydantic AI Agent runtime for turn execution with typed memory_propose_update tool.
Replaces manual provider tool protocol handling with Agent-managed tool loop.
"""

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Literal

import structlog
from pydantic_ai import Agent
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    CachePoint,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)

from assistant.agent.ask_question_extractor import _extract_pending_ask_question
from assistant.agent.constants import ASK_QUESTION_TOOL_NAME
from assistant.agent.message_converters import (
    _llm_messages_to_history,
    _message_to_user_prompt_content,
)
from assistant.agent.session_record_builder import _new_messages_to_session_records
from assistant.agent.system_prompt_builder import (
    _compose_system_prompt,
    current_date_instruction,
    current_time_note,
    resolve_timezone,
)
from assistant.agent.tools import TurnDeps, get_agent_mcp_toolsets, get_agent_tools
from assistant.agent.tools.registry import ActiveCapabilities, active_capabilities_for
from assistant.core.capabilities.snapshot import CapabilitySnapshot
from assistant.core.config.schemas import ModelConfig, RuntimeConfig
from assistant.extensions.first_party.memory import normalize_candidate_for_upsert

logger = structlog.get_logger(__name__)

__all__ = [
    "PydanticAITurnAdapter",
    "ToolCallFailedWithPartial",
    "TurnCancelledWithPartial",
    "TurnDeps",
    "_extract_pending_ask_question",
    "_new_messages_to_session_records",
    "_llm_messages_to_history",
    "_normalize_candidate_for_upsert",
]


class ToolCallFailedWithPartial(UnexpectedModelBehavior):
    """Raised when tool-arg retries are exhausted; carries partial messages and recovered text.

    Subclasses UnexpectedModelBehavior so existing handlers still catch it.
    The ``recovered_text`` is the model's own pre-tool-call explanation (if any),
    which can be surfaced to the user instead of a generic error.
    """

    def __init__(
        self,
        message: str,
        *,
        partial_messages: list[ModelMessage],
        recovered_text: str,
        body: str | None = None,
    ) -> None:
        super().__init__(message, body=body)
        self.partial_messages = partial_messages
        self.recovered_text = recovered_text


class TurnCancelledWithPartial(asyncio.CancelledError):
    """Raised when a turn is cancelled; carries partial messages captured so far.

    Subclasses CancelledError so existing ``except asyncio.CancelledError`` handlers
    still work.  Callers that want the partial context check for this subclass first.
    """

    def __init__(self, partial_messages: list[ModelMessage]) -> None:
        super().__init__()
        self.partial_messages = partial_messages


def _inject_cancellation_results(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Return messages with synthetic 'user_cancelled' ToolReturnParts injected.

    Any ToolCallPart without a corresponding ToolReturnPart in the same message list
    gets a synthetic cancelled result appended as a new ModelRequest.  This ensures
    the persisted history satisfies the replay invariant (every tool call has a result).
    """
    completed_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    completed_ids.add(part.tool_call_id)

    pending: list[ToolCallPart] = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for resp_part in msg.parts:
                if (
                    isinstance(resp_part, ToolCallPart)
                    and resp_part.tool_call_id not in completed_ids
                ):
                    pending.append(resp_part)

    if not pending:
        return messages

    cancelled_parts: list[ToolReturnPart] = [
        ToolReturnPart(
            tool_name=call.tool_name,
            content='{"status": "cancelled", "reason": "user_cancelled"}',
            tool_call_id=call.tool_call_id,
            outcome="denied",
        )
        for call in pending
    ]
    return list(messages) + [ModelRequest(parts=cancelled_parts)]


def _extract_recovered_text(messages: list[ModelMessage]) -> str:
    """Extract the model's explanatory text from partial messages.

    Scans ModelResponse parts for TextPart content that preceded
    the failed tool call, returning the last non-empty text found.
    """
    # "Last wins": each non-empty TextPart overwrites the previous, so the
    # most recent model explanation is the one surfaced to the user.
    recovered = ""
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, TextPart) and part.content:
                    recovered = part.content.strip()
    return recovered


def _last_tool_call_name(messages: list[ModelMessage]) -> str | None:
    """Return the tool name from the last ToolCallPart in *messages*, or None."""
    name: str | None = None
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart):
                    name = part.tool_name
    return name


def _last_request_input_tokens(messages: list[ModelMessage]) -> int | None:
    """Return the input size of the most recent model request in *messages*.

    This is the real context size the model saw on its last call. pydantic-ai's
    ``RequestUsage.input_tokens`` already includes cache reads/writes, so no extra
    cache arithmetic is needed. ``RunUsage`` (``result.usage``) instead sums all
    requests of the run and overstates the context on multi-request (tool) turns.

    Responses that report no input tokens (provider sent no usage) are skipped;
    returns ``None`` when no response in *messages* carries usage.
    """
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse) and msg.usage.input_tokens > 0:
            return msg.usage.input_tokens
    return None


def _normalize_candidate_for_upsert(candidate: dict[str, Any] | None) -> dict[str, Any]:
    """Backward-compatible wrapper for existing tests/importers."""
    return normalize_candidate_for_upsert(candidate)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _is_anthropic_model(model: str) -> bool:
    """Whether *model* (a pydantic-ai model string) is served by the Anthropic provider."""
    return model.startswith(("anthropic:", "claude-"))


def _cache_settings(model: str, model_config: ModelConfig) -> dict[str, Any]:
    """Anthropic prompt-cache model settings for one turn on *model*.

    The system prompt always gets an explicit breakpoint; it also covers the tool
    definitions, which precede it in Anthropic's cache prefix (tools -> system ->
    messages), so they need no breakpoint of their own. When ``prompt_cache_history``
    is on, ``anthropic_cache`` adds Anthropic's automatic (top-level) cache breakpoint:
    the server puts it on the last cacheable block and it moves forward as the
    conversation grows, so every later request of the turn (tool loop) and the next
    turn read the replayed history from cache instead of paying full input price for
    it. ``run_turn`` uses the other 2 of Anthropic's 4 breakpoint slots: one on the
    last replayed user prompt (see ``_with_history_cache_point``) and one on the
    current prompt before its time note (see ``run_turn``).

    Returns no settings for non-Anthropic models.
    """
    if not _is_anthropic_model(model):
        return {}
    settings: dict[str, Any] = {"anthropic_cache_instructions": True}
    if model_config.prompt_cache_history:
        settings["anthropic_cache"] = model_config.prompt_cache_history_ttl
    return settings


def _with_history_cache_point(
    history: list[ModelMessage], ttl: Literal["5m", "1h"]
) -> list[ModelMessage]:
    """Return *history* with an explicit cache breakpoint after its last user prompt.

    The automatic breakpoint (``anthropic_cache``) of a turn's first request sits on
    that turn's user prompt, so it writes a cache entry for "prefix + user prompt".
    The next turn replays the same prefix and the same user prompt, followed by the
    turn's replayed body (tool calls/results; thinking dropped, texts merged), which
    differs from what the model saw during the turn. Anthropic looks back only ~20
    blocks from a breakpoint for an earlier entry, so after a turn with ~7-9+ tool
    rounds the next turn's automatic breakpoint finds nothing and the whole history is
    written again at the cache-write price. A breakpoint on the last replayed user
    prompt lands exactly on the entry the previous turn wrote: the next turn reads
    the history up to there and writes only the last turn's body.

    It takes the 4th breakpoint slot (system prompt, tool definitions, automatic).
    The marked message is copied; *history* itself is not modified.
    """
    for index in range(len(history) - 1, -1, -1):
        message = history[index]
        if not isinstance(message, ModelRequest):
            continue
        for part_index in range(len(message.parts) - 1, -1, -1):
            part = message.parts[part_index]
            if not isinstance(part, UserPromptPart):
                continue
            content: list[UserContent] = (
                [part.content] if isinstance(part.content, str) else list(part.content)
            )
            parts = list(message.parts)
            parts[part_index] = replace(part, content=[*content, CachePoint(ttl=ttl)])
            return [*history[:index], replace(message, parts=parts), *history[index + 1 :]]
    return history


def _create_agent(
    model_id: str,
    system_prompt: str,
    config: RuntimeConfig,
    active: ActiveCapabilities,
    instructions: Callable[[], str] | None = None,
) -> Agent[TurnDeps, str]:
    """Create Agent with memory_propose_update tool. Output type is str (final assistant text).

    ``instructions`` is evaluated on every run (a dynamic instruction placed after the
    cached static system prompt), so per-turn facts never go stale in a cached adapter.
    """
    return Agent(
        model_id,
        deps_type=TurnDeps,
        system_prompt=system_prompt,
        instructions=instructions,
        # tools: keep at 0 to prevent loops; output: allow 1 validation retry
        retries={"tools": 0, "output": 1},
        tools=get_agent_tools(config, active),
        toolsets=get_agent_mcp_toolsets(config, active),
    )


class PydanticAITurnAdapter:
    """Runs one orchestrator turn via Pydantic AI Agent.

    The system prompt and tool set are built once from ``snapshot`` (one capability
    revision); the adapter cache builds a new adapter when the revision changes. The
    current date and timezone are a dynamic instruction; the current time is appended to the
    turn's user prompt (see ``run_turn``). Both come from ``clock`` in the configured app timezone.
    """

    def __init__(
        self,
        model_id: str,
        max_tokens: int = 1024,
        config: RuntimeConfig | None = None,
        snapshot: CapabilitySnapshot | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._model_id = model_id
        self._max_tokens = max_tokens
        if config is None or snapshot is None:
            raise ValueError(
                "PydanticAITurnAdapter requires config and a capability snapshot "
                "for capability-gated tools"
            )
        active = active_capabilities_for(config, snapshot)
        self._clock = clock
        self._timezone, self._timezone_name = resolve_timezone(config.app.timezone)
        self._model_config = config.model
        self._revision = snapshot.revision
        self._system_prompt = _compose_system_prompt(active)
        self._agent = _create_agent(
            model_id, self._system_prompt, config, active, instructions=self._date_instruction
        )

    def _date_instruction(self) -> str:
        return current_date_instruction(self._clock(), self._timezone, self._timezone_name)

    @property
    def system_prompt(self) -> str:
        """Static (cached) system prompt used for each turn."""
        return self._system_prompt

    @property
    def capability_revision(self) -> int:
        """Capability snapshot revision this adapter was built from."""
        return self._revision

    async def run_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        deps: TurnDeps,
        trace_id: str,
        model_id: str | None = None,
    ) -> tuple[str, list[ModelMessage], dict[str, int] | None]:
        """
        Execute one turn. messages includes history + current user message (last).
        Returns (response_text, new_messages, usage).
        When model_id is provided, uses it for this turn; otherwise uses default.
        Raises TurnCancelledWithPartial (subclass of CancelledError) if cancelled,
        carrying whatever messages were captured before the cancellation.
        """
        from pydantic_ai import CallToolsNode

        if not messages:
            return "", [], None
        effective_model = model_id if model_id else self._model_id
        if effective_model and not effective_model.startswith("anthropic:"):
            effective_model = f"anthropic:{effective_model}"
        current_prompt = _message_to_user_prompt_content(messages[-1])
        user_prompt: list[UserContent] = (
            ([current_prompt] if current_prompt else [])
            if isinstance(current_prompt, str)
            else list(current_prompt)
        )
        history_msgs = messages[:-1] if len(messages) > 1 else []
        history = _llm_messages_to_history(history_msgs)
        # pydantic_ai only injects SystemPromptPart when message_history is empty.
        # On continuation turns, prepend it so the Anthropic backend always receives
        # the `system` parameter regardless of turn number.
        if history:
            history = [
                ModelRequest(parts=[SystemPromptPart(content=self._system_prompt)]),
                *history,
            ]
        run_model = effective_model or self._model_id
        cache_settings = _cache_settings(run_model, self._model_config)
        if "anthropic_cache" in cache_settings:
            history = _with_history_cache_point(history, cache_settings["anthropic_cache"])
            # Cache the prompt without the time note: the next turn replays it without the
            # note, and its history breakpoint reads exactly this entry.
            user_prompt.append(CachePoint(ttl=cache_settings["anthropic_cache"]))
        # Computed once per run, so every request of the tool loop has the same prefix. It sits
        # after every history breakpoint and is not persisted: session records keep the user
        # message as received and ignore the run's UserPromptPart.
        user_prompt.append(current_time_note(self._clock(), self._timezone, self._timezone_name))
        model_settings: dict[str, Any] = {
            "max_tokens": self._max_tokens,
            **cache_settings,
        }
        async with self._agent.iter(  # type: ignore[call-overload]
            user_prompt,
            message_history=history,
            deps=deps,
            model=run_model,
            model_settings=model_settings,
        ) as agent_run:
            streamed_texts: list[str] = []
            _buffered_text: str | None = None
            try:
                async for node in agent_run:
                    if isinstance(node, CallToolsNode):
                        # Flush the previously buffered text now that the tools from the
                        # prior iteration have completed.  This ensures agent messages appear
                        # *after* the actions they describe rather than before them.
                        if _buffered_text is not None and deps.streaming_text_notifier is not None:
                            with contextlib.suppress(Exception):
                                await deps.streaming_text_notifier(_buffered_text)
                                streamed_texts.append(_buffered_text)
                            _buffered_text = None

                        # Buffer any text from this response; it will be flushed once the
                        # current tool calls complete (next iteration or after the loop).
                        if deps.streaming_text_notifier is not None:
                            text_parts = [
                                p
                                for p in node.model_response.parts
                                if isinstance(p, TextPart) and p.content
                            ]
                            if text_parts:
                                _buffered_text = "\n\n".join(p.content for p in text_parts).strip()

                        for part in node.model_response.parts:
                            if isinstance(part, ToolCallPart):
                                # NOTE: raw_args may contain user-provided PII
                                # or secrets.  This log is DEBUG-only and must
                                # never be raised to INFO+ in production.
                                logger.debug(
                                    "turn.tool_call_raw_args",
                                    tool_name=part.tool_name,
                                    tool_call_id=part.tool_call_id,
                                    raw_args=part.args_as_json_str(),
                                    trace_id=trace_id,
                                )
                                if deps.tool_call_notifier is not None:
                                    with contextlib.suppress(Exception):
                                        await deps.tool_call_notifier(
                                            part.tool_name, part.args_as_json_str()
                                        )
            except asyncio.CancelledError:
                # Capture whatever messages were processed before cancellation so the
                # caller can persist them and keep session history intact.
                partial: list[ModelMessage] = []
                with contextlib.suppress(Exception):
                    partial = list(agent_run.new_messages())
                raise TurnCancelledWithPartial(_inject_cancellation_results(partial)) from None
            except UnexpectedModelBehavior as umb_exc:
                # Tool-arg retries exhausted (e.g. empty args on delegate_subagent_task).
                # Extract the model's pre-tool-call text so the caller can surface it
                # instead of a generic error.
                partial_msgs: list[ModelMessage] = []
                with contextlib.suppress(Exception):
                    partial_msgs = list(agent_run.new_messages())
                recovered = _extract_recovered_text(partial_msgs)
                # Include the failing tool name for easier triage.
                failed_tool = _last_tool_call_name(partial_msgs)
                msg = (
                    f"Tool call failed after retries exhausted (tool={failed_tool})"
                    if failed_tool
                    else "Tool call failed after retries exhausted"
                )
                raise ToolCallFailedWithPartial(
                    msg,
                    partial_messages=partial_msgs,
                    recovered_text=recovered,
                    body=str(umb_exc),
                ) from umb_exc

            # Flush any text buffered from the last CallToolsNode: those tools have
            # now completed (loop exited normally).
            if _buffered_text is not None and deps.streaming_text_notifier is not None:
                with contextlib.suppress(Exception):
                    await deps.streaming_text_notifier(_buffered_text)
                    streamed_texts.append(_buffered_text)

        result = agent_run.result
        if result is None:
            return "", [], None
        response_text = result.output
        new_msgs = result.new_messages()

        # When ask_question completed successfully, pydantic_ai still makes one final
        # LLM call after the tool returns.  That call's output (result.output) typically
        # echoes content already visible to the user, producing a duplicate.  Discard it.
        ask_question_asked = any(
            isinstance(part, ToolReturnPart)
            and part.tool_name == ASK_QUESTION_TOOL_NAME
            and '"question_asked"' in (part.content if isinstance(part.content, str) else "")
            for msg in new_msgs
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )

        # When streaming_text_notifier is set, intermediate texts were already sent to
        # the user in real time during the agent loop — do not re-include them in
        # response_text.  Without the notifier (e.g. tests), fall back to accumulation
        # so nothing is lost.
        streaming_active = deps.streaming_text_notifier is not None
        intermediate_texts: list[str] = []
        if not streaming_active:
            for msg in list(new_msgs):
                if isinstance(msg, ModelResponse):
                    text_parts = [p for p in msg.parts if isinstance(p, TextPart) and p.content]
                    tool_parts = [p for p in msg.parts if isinstance(p, ToolCallPart)]
                    if text_parts and tool_parts:
                        intermediate_texts.append(" ".join(p.content for p in text_parts).strip())

        # When streaming was active, discard result.output if it duplicates a text that
        # was already streamed (model echoing its own intermediate response after tools).
        if (
            streaming_active
            and response_text
            and response_text.strip() in {t.strip() for t in streamed_texts}
        ):
            response_text = ""

        if ask_question_asked:
            # Discard result.output (echo); use accumulated intermediate texts if any.
            response_text = "\n\n".join(intermediate_texts) if intermediate_texts else ""
        elif intermediate_texts:
            if response_text:
                response_text = "\n\n".join(intermediate_texts) + "\n\n" + response_text
            else:
                response_text = "\n\n".join(intermediate_texts)
        usage = None
        usage_obj = result.usage
        if usage_obj is not None:
            # input/output_tokens are run totals (billing, /usage); input_tokens
            # includes the cache_* tokens, stored separately so /usage prices them
            # at cache rates. last_request_input_tokens is the context size used
            # for compaction.
            usage = {
                "input_tokens": usage_obj.input_tokens or 0,
                "output_tokens": usage_obj.output_tokens or 0,
                "cache_read_tokens": usage_obj.cache_read_tokens or 0,
                "cache_write_tokens": usage_obj.cache_write_tokens or 0,
                "cache_write_1h_tokens": usage_obj.cache_write_1h_tokens or 0,
            }
            last_request_input = _last_request_input_tokens(new_msgs)
            if last_request_input is not None:
                usage["last_request_input_tokens"] = last_request_input
        return response_text, list(new_msgs), usage
