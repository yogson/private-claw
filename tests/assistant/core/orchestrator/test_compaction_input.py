"""Summarizer input of the rolling structured compaction summary (#138).

Tool context (name, truncated arguments and result, total cap), the interrupted-turn
marker, the previous summaries as the state to update, and the default prompt sections.
All data is synthetic.
"""

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog

from assistant.agent.interfaces import LLMMessage, MessageRole
from assistant.core.orchestrator import compaction
from assistant.core.orchestrator.compaction import (
    SUMMARIZER_PROMPT,
    SUMMARY_SECTIONS,
    TOOL_ARGS_MAX_CHARS,
    TOOL_CONTEXT_MAX_CHARS,
    TOOL_RESULT_MAX_CHARS,
    ChatCompactionService,
)
from assistant.core.orchestrator.payloads import records_to_messages
from assistant.store.filesystem.replay import INTERRUPTED_TURN_MARKER, model_facing_turn_records
from assistant.store.models import SessionRecord, SessionRecordType, TurnTerminalStatus

_TS = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def _rec(seq: int, turn: str, rtype: SessionRecordType, payload: dict) -> SessionRecord:
    return SessionRecord(
        session_id="s1",
        sequence=seq,
        event_id=f"e-{seq}",
        turn_id=turn,
        timestamp=_TS,
        record_type=rtype,
        payload=payload,
    )


def _user(seq: int, turn: str, text: str) -> SessionRecord:
    return _rec(
        seq, turn, SessionRecordType.USER_MESSAGE, {"message_id": f"u{seq}", "content": text}
    )


def _assistant(seq: int, turn: str, text: str) -> SessionRecord:
    return _rec(
        seq, turn, SessionRecordType.ASSISTANT_MESSAGE, {"message_id": f"a{seq}", "content": text}
    )


def _call(seq: int, turn: str, call_id: str, name: str, args: dict) -> SessionRecord:
    return _rec(
        seq,
        turn,
        SessionRecordType.ASSISTANT_TOOL_CALL,
        {
            "message_id": f"c{seq}",
            "tool_call_id": call_id,
            "tool_name": name,
            "arguments_json": json.dumps(args),
        },
    )


def _result(seq: int, turn: str, call_id: str, name: str, result: object) -> SessionRecord:
    return _rec(
        seq,
        turn,
        SessionRecordType.TOOL_RESULT,
        {
            "message_id": f"r{seq}",
            "tool_call_id": call_id,
            "tool_name": name,
            "result": result,
            "error": None,
        },
    )


def _terminal(seq: int, turn: str, status: TurnTerminalStatus) -> SessionRecord:
    return _rec(seq, turn, SessionRecordType.TURN_TERMINAL, {"status": status.value})


def _format(records: list[SessionRecord]) -> str:
    return ChatCompactionService._format_for_summary(  # noqa: SLF001
        records_to_messages(model_facing_turn_records(records))
    )


class TestToolContext:
    def test_tool_call_arguments_and_result_reach_summarizer(self) -> None:
        records = [
            _user(0, "t1", "Merge the fix"),
            _assistant(1, "t1", "Merging."),
            _call(2, "t1", "c1", "shell_execute", {"command": "gh pr merge 4242 --squash"}),
            _result(3, "t1", "c1", "shell_execute", {"stdout": "Merged PR #4242 as abc1234def"}),
            _assistant(4, "t1", "Done."),
            _terminal(5, "t1", TurnTerminalStatus.COMPLETED),
        ]

        text = _format(records)

        assert "[Tool call: shell_execute(command=gh pr merge 4242 --squash)]" in text
        assert "Merged PR #4242 as abc1234def" in text
        assert "[Tool result for shell_execute:" in text

    def test_ask_question_text_reaches_summarizer(self) -> None:
        records = [
            _user(0, "t1", "Plan?"),
            _assistant(1, "t1", ""),
            _call(2, "t1", "c1", "ask_question", {"question": "Как поступаем с планом W7?"}),
            _result(3, "t1", "c1", "ask_question", {"status": "sent"}),
            _assistant(4, "t1", "Asked."),
            _terminal(5, "t1", TurnTerminalStatus.COMPLETED),
        ]

        assert "question=Как поступаем с планом W7?" in _format(records)

    def test_long_arguments_and_result_are_truncated(self) -> None:
        body = "x" * 5000
        records = [
            _user(0, "t1", "write"),
            _assistant(1, "t1", ""),
            _call(2, "t1", "c1", "write_file", {"path": "/tmp/notes.md", "content": body}),
            _result(3, "t1", "c1", "write_file", "y" * 3000),
            _assistant(4, "t1", "ok"),
            _terminal(5, "t1", TurnTerminalStatus.COMPLETED),
        ]

        text = _format(records)

        call_line = next(line for line in text.splitlines() if "[Tool call: write_file(" in line)
        assert "path=/tmp/notes.md" in call_line  # key argument kept before the bulky one
        assert len(call_line) < TOOL_ARGS_MAX_CHARS + 100
        assert "…[truncated" in call_line
        assert (
            "y" * TOOL_RESULT_MAX_CHARS + f"…[truncated {3000 - TOOL_RESULT_MAX_CHARS} chars]"
            in text
        )
        assert "y" * (TOOL_RESULT_MAX_CHARS + 1) not in text

    def test_non_ascii_result_is_readable(self) -> None:
        records = [
            _user(0, "t1", "check"),
            _assistant(1, "t1", ""),
            _call(2, "t1", "c1", "wiki_search", {"query": "решение"}),
            _result(3, "t1", "c1", "wiki_search", {"title": "Решение D9.3"}),
            _assistant(4, "t1", "ok"),
            _terminal(5, "t1", TurnTerminalStatus.COMPLETED),
        ]

        text = _format(records)

        assert "Решение D9.3" in text
        assert "\\u" not in text

    def test_total_tool_context_is_capped_keeping_newest(self) -> None:
        records: list[SessionRecord] = []
        seq = 0
        count = 400
        for i in range(count):
            turn = f"t{i}"
            records += [
                _user(seq, turn, f"step {i}"),
                _assistant(seq + 1, turn, ""),
                _call(seq + 2, turn, f"c{i}", "shell", {"command": f"cat file-{i:03d}"}),
                _result(seq + 3, turn, f"c{i}", "shell", f"OUT{i:03d}-" + "z" * 1000),
                _assistant(seq + 4, turn, f"done {i}"),
                _terminal(seq + 5, turn, TurnTerminalStatus.COMPLETED),
            ]
            seq += 6

        text = _format(records)

        tool_chars = sum(len(line) for line in text.splitlines() if line.startswith("[Tool "))
        assert tool_chars <= TOOL_CONTEXT_MAX_CHARS + 2 * count * len("[Tool result for shell]")
        assert f"OUT{count - 1:03d}-" in text  # newest keeps detail
        assert "OUT000-" not in text  # oldest is name-only
        assert "[Tool call: shell]" in text and "[Tool result for shell]" in text
        assert "step 0" in text and "done 0" in text  # message text is never dropped

    def test_formatting_is_deterministic(self) -> None:
        records = [
            _user(0, "t1", "go"),
            _assistant(1, "t1", ""),
            _call(2, "t1", "c1", "tool", {"b": 1, "a": [1, 2]}),
            _result(3, "t1", "c1", "tool", {"k": "v"}),
            _assistant(4, "t1", "ok"),
            _terminal(5, "t1", TurnTerminalStatus.COMPLETED),
        ]

        assert _format(records) == _format(list(records))

    def test_delegation_completion_keeps_payload_without_usage(self) -> None:
        payload = {
            "type": "delegation_completion",
            "task_id": "dlg-000000000001",
            "status": "completed",
            "summary": "Opened PR #77 on branch feat/x, commit 0a1b2c3.",
            "usage": {"input_tokens": 5, "iterations": [{"input_tokens": 1}] * 50},
            "parent_turn_id": "turn-123",
        }
        records = [
            _user(0, "t1", "[[DELEGATION_COMPLETED]]\n" + json.dumps(payload)),
            _assistant(1, "t1", "Task finished."),
            _terminal(2, "t1", TurnTerminalStatus.COMPLETED),
        ]

        text = _format(records)

        assert "[[DELEGATION_COMPLETED]]" in text
        assert "dlg-000000000001" in text and "Opened PR #77" in text
        assert "iterations" not in text and "input_tokens" not in text
        assert "turn-123" not in text


class TestInterruptedMarker:
    @pytest.mark.parametrize("terminal", [None, TurnTerminalStatus.INTERRUPTED])
    def test_interrupted_turn_has_marker(self, terminal: TurnTerminalStatus | None) -> None:
        records = [
            _user(0, "t1", "Deploy the release"),
            _assistant(1, "t1", "ok"),
            _terminal(2, "t1", TurnTerminalStatus.COMPLETED),
            _user(3, "t2", "Restart the service"),
        ]
        if terminal is not None:
            records.append(_terminal(4, "t2", terminal))

        text = _format(records)

        assert text.index("Restart the service") < text.index(INTERRUPTED_TURN_MARKER)
        assert text.count(INTERRUPTED_TURN_MARKER) == 1


class TestRollingInput:
    @pytest.mark.asyncio
    async def test_previous_summary_is_given_as_current_state(self) -> None:
        svc = ChatCompactionService.__new__(ChatCompactionService)
        svc._max_tokens = 1024  # noqa: SLF001
        svc._agent = MagicMock()  # noqa: SLF001
        svc._agent.run = AsyncMock(return_value=MagicMock(output="new"))  # noqa: SLF001

        await svc.summarize(
            [LLMMessage(role=MessageRole.USER, content="latest turn")],
            "trace",
            now=datetime(2026, 11, 27, 9, 32, tzinfo=UTC),
            previous_summaries=["## Active work\n- PR #12: open"],
        )

        prompt = svc._agent.run.call_args.args[0]  # noqa: SLF001
        assert prompt.startswith("[Current date and time: 2026-11-27 09:32 UTC.")
        current = prompt.split("<current_summary>")[1].split("</current_summary>")[0]
        assert "PR #12: open" in current
        new_turns = prompt.split("<new_turns>")[1].split("</new_turns>")[0]
        assert "USER: latest turn" in new_turns
        assert "replaces the current summary" in prompt

    def test_several_legacy_summaries_are_given_in_order_to_merge(self) -> None:
        prompt = compaction.build_summarizer_input(
            "USER: hi", ["first summary", "second summary"], datetime(2026, 1, 1, tzinfo=UTC)
        )

        current = prompt.split("<current_summary>")[1]
        assert "merge them" in current
        assert current.index("Summary 1 of 2") < current.index("first summary")
        assert current.index("first summary") < current.index("second summary")

    def test_first_compaction_has_empty_state(self) -> None:
        prompt = compaction.build_summarizer_input("USER: hi", [], datetime(2026, 1, 1, tzinfo=UTC))

        assert "first compaction" in prompt.split("<current_summary>")[1]


class TestPrompt:
    def test_default_prompt_has_structured_sections_and_rules(self) -> None:
        for section in SUMMARY_SECTIONS:
            assert f"## {section}" in SUMMARIZER_PROMPT
        lowered = SUMMARIZER_PROMPT.lower()
        assert "one updated summary" in lowered
        assert "delete items that are closed" in lowered
        assert "in progress" in lowered
        assert "identifiers verbatim" in lowered
        assert "conversation's language" in lowered

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def test_custom_prompt_without_sections_logs_warning(self) -> None:
        with structlog.testing.capture_logs() as logs:
            ChatCompactionService(model_id="claude-haiku-4-5", prompt="Summarize briefly.")

        warnings = [e for e in logs if e["event"] == "compaction.custom_prompt_unstructured"]
        assert len(warnings) == 1
        assert warnings[0]["missing_sections"] == list(SUMMARY_SECTIONS)

    def test_default_and_structured_custom_prompt_do_not_warn(self) -> None:
        with structlog.testing.capture_logs() as logs:
            ChatCompactionService(model_id="claude-haiku-4-5")
            ChatCompactionService(model_id="claude-haiku-4-5", prompt=SUMMARIZER_PROMPT + "\nX")

        assert not [e for e in logs if e["event"] == "compaction.custom_prompt_unstructured"]
