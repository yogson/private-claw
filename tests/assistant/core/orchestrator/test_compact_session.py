"""Orchestrator-level tests for _compact_session and _should_compact_session."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from assistant.core.config.schemas import CompactionConfig
from assistant.core.orchestrator.payloads import records_to_messages
from assistant.core.orchestrator.service import Orchestrator, _replay_gap
from assistant.store.models import (
    SessionRecord,
    SessionRecordType,
    SystemMessageScope,
    TurnTerminalStatus,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rec(
    session_id: str = "s1",
    sequence: int = 0,
    turn_id: str = "t1",
    event_id: str | None = None,
    record_type: SessionRecordType = SessionRecordType.USER_MESSAGE,
    payload: dict | None = None,
) -> SessionRecord:
    return SessionRecord(
        session_id=session_id,
        sequence=sequence,
        event_id=event_id or f"evt-{sequence}",
        turn_id=turn_id,
        timestamp=datetime.now(UTC),
        record_type=record_type,
        payload=payload or {"message_id": f"m-{sequence}", "content": "test"},
    )


def _system(sequence: int, turn_id: str = "t0") -> SessionRecord:
    return _rec(
        sequence=sequence,
        turn_id=turn_id,
        record_type=SessionRecordType.SYSTEM_MESSAGE,
        payload={
            "message_id": f"sys-{sequence}",
            "content": "system prompt",
            "scope": SystemMessageScope.SESSION.value,
        },
    )


def _compaction_summary(
    sequence: int,
    content: str = "[Session Compacted - Pass 1]\n\nSummary of previous conversation.",
    turn_id: str = "compaction-2024-01-01T00:00:00",
) -> SessionRecord:
    return _rec(
        sequence=sequence,
        turn_id=turn_id,
        event_id=f"compaction-{sequence}",
        record_type=SessionRecordType.COMPACTION_SUMMARY,
        payload={
            "message_id": f"summary-{sequence}",
            "content": content,
            "scope": SystemMessageScope.SESSION.value,
        },
    )


def _assistant_with_usage(
    sequence: int,
    turn_id: str = "t1",
    input_tokens: int = 1000,
    output_tokens: int = 500,
    last_request_input_tokens: int | None = None,
) -> SessionRecord:
    """Assistant record with usage; by default a single-request turn (context == total)."""
    return _rec(
        sequence=sequence,
        turn_id=turn_id,
        record_type=SessionRecordType.ASSISTANT_MESSAGE,
        payload={
            "message_id": f"m-{sequence}",
            "content": "response",
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "last_request_input_tokens": (
                    input_tokens if last_request_input_tokens is None else last_request_input_tokens
                ),
            },
        },
    )


def _terminal(
    sequence: int,
    turn_id: str = "t1",
) -> SessionRecord:
    return _rec(
        sequence=sequence,
        turn_id=turn_id,
        record_type=SessionRecordType.TURN_TERMINAL,
        payload={"status": TurnTerminalStatus.COMPLETED.value},
    )


# ---------------------------------------------------------------------------
# Fixture: build a minimal Orchestrator with mocked dependencies
# ---------------------------------------------------------------------------


def _make_compaction_config(**overrides: object) -> CompactionConfig:
    defaults = {
        "enabled": True,
        "token_threshold": 10_000,
        "min_turns_before_compact": 2,
        "max_compactions": 3,
        # Tests pre-date the kept-window feature — default to 0 so they keep
        # exercising the "summarize everything" path unless they opt in.
        "keep_recent_turns": 0,
    }
    defaults.update(overrides)
    return CompactionConfig(**defaults)  # type: ignore[arg-type]


def _build_orchestrator(
    session_records: list[SessionRecord],
    compaction_config: CompactionConfig | None = None,
) -> Orchestrator:
    """Create an Orchestrator with mocked store & compaction service."""
    cfg = compaction_config or _make_compaction_config()

    runtime_config = MagicMock()
    runtime_config.compaction = cfg

    store = MagicMock()
    store.sessions = AsyncMock()
    store.sessions.read_session = AsyncMock(return_value=list(session_records))
    store.sessions.clear_session = AsyncMock(return_value=True)
    store.sessions.append = AsyncMock()
    store.sessions.replace_session = AsyncMock()

    idempotency = MagicMock()
    session_factory = MagicMock()

    mock_service = AsyncMock()
    mock_service.summarize = AsyncMock(return_value="Summary of conversation.")

    with patch(
        "assistant.core.orchestrator.service.ChatCompactionService",
        return_value=mock_service,
    ):
        orch = Orchestrator(
            store=store,
            config=runtime_config,
            idempotency=idempotency,
            session_factory=session_factory,
        )

    return orch


# ---------------------------------------------------------------------------
# _should_compact_session tests
# ---------------------------------------------------------------------------


class TestShouldCompactSession:
    @pytest.mark.asyncio
    async def test_returns_none_when_disabled(self) -> None:
        cfg = _make_compaction_config(enabled=False)
        orch = _build_orchestrator([], compaction_config=cfg)
        # Disabled means compaction_service is None
        orch._compaction_service = None  # noqa: SLF001
        result = await orch._should_compact_session("s1")  # noqa: SLF001
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_below_threshold(self) -> None:
        # 1500 total tokens < 10_000 threshold
        records = [
            _assistant_with_usage(0, turn_id="t1", input_tokens=500, output_tokens=500),
            _assistant_with_usage(1, turn_id="t2", input_tokens=200, output_tokens=300),
            _terminal(2, turn_id="t1"),
            _terminal(3, turn_id="t2"),
        ]
        orch = _build_orchestrator(records)
        result = await orch._should_compact_session("s1")  # noqa: SLF001
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_too_few_turns(self) -> None:
        # Tokens above threshold but only 1 turn (min_turns_before_compact=2)
        records = [
            _assistant_with_usage(0, turn_id="t1", input_tokens=8000, output_tokens=5000),
            _terminal(1, turn_id="t1"),
        ]
        orch = _build_orchestrator(records)
        result = await orch._should_compact_session("s1")  # noqa: SLF001
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_records_when_compaction_needed(self) -> None:
        # calculate_session_total_tokens uses the last assistant record's input_tokens,
        # so the most-recent record must exceed the threshold (10_000) on its own.
        records = [
            _assistant_with_usage(0, turn_id="t1", input_tokens=5000, output_tokens=3000),
            _terminal(1, turn_id="t1"),
            _assistant_with_usage(2, turn_id="t2", input_tokens=12_000, output_tokens=3000),
            _terminal(3, turn_id="t2"),
        ]
        orch = _build_orchestrator(records)
        result = await orch._should_compact_session("s1")  # noqa: SLF001
        assert result is not None
        assert len(result) == 4

    @pytest.mark.asyncio
    async def test_summed_run_usage_above_threshold_does_not_trigger(self) -> None:
        # #102: a 3-request turn of 5k each sums to 15k (> 10_000 threshold), but
        # the real context (last request) is 5k: no compaction.
        records = [
            _assistant_with_usage(0, turn_id="t1", input_tokens=5000, output_tokens=300),
            _terminal(1, turn_id="t1"),
            _assistant_with_usage(
                2,
                turn_id="t2",
                input_tokens=15_000,
                output_tokens=300,
                last_request_input_tokens=5000,
            ),
            _terminal(3, turn_id="t2"),
        ]
        orch = _build_orchestrator(records)
        assert await orch._should_compact_session("s1") is None  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_last_request_above_threshold_triggers(self) -> None:
        records = [
            _assistant_with_usage(0, turn_id="t1", input_tokens=5000, output_tokens=300),
            _terminal(1, turn_id="t1"),
            _assistant_with_usage(
                2,
                turn_id="t2",
                input_tokens=25_000,
                output_tokens=300,
                last_request_input_tokens=13_000,
            ),
            _terminal(3, turn_id="t2"),
        ]
        orch = _build_orchestrator(records)
        assert await orch._should_compact_session("s1") is not None  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_legacy_summed_usage_does_not_trigger(self) -> None:
        # Records persisted before #102 carry only the summed run total: context
        # size unknown, so no compaction on the inflated number.
        legacy = _rec(
            sequence=2,
            turn_id="t2",
            record_type=SessionRecordType.ASSISTANT_MESSAGE,
            payload={
                "message_id": "m-2",
                "content": "response",
                "usage": {"input_tokens": 50_000, "output_tokens": 300},
            },
        )
        records = [
            _assistant_with_usage(0, turn_id="t1", input_tokens=5000, output_tokens=300),
            _terminal(1, turn_id="t1"),
            legacy,
            _terminal(3, turn_id="t2"),
        ]
        orch = _build_orchestrator(records)
        assert await orch._should_compact_session("s1") is None  # noqa: SLF001


# ---------------------------------------------------------------------------
# _compact_session tests
# ---------------------------------------------------------------------------


class TestCompactSession:
    @pytest.mark.asyncio
    async def test_max_compactions_enforcement(self) -> None:
        """When max_compactions is reached, _compact_session returns early without clearing."""
        cfg = _make_compaction_config(max_compactions=2)
        records = [
            _system(0),
            _compaction_summary(1, content="Pass 1", turn_id="compaction-1"),
            _compaction_summary(2, content="Pass 2", turn_id="compaction-2"),
            _rec(sequence=3, turn_id="t1"),
            _terminal(4, turn_id="t1"),
        ]
        orch = _build_orchestrator(records, compaction_config=cfg)

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

            # Should have logged warning about limit
            mock_logger.warning.assert_called_once()
            call_args = mock_logger.warning.call_args
            assert "compaction_limit_reached" in call_args[0][0]

        # Session must NOT have been replaced
        orch._store.sessions.replace_session.assert_not_called()  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_happy_path_preserves_system_and_summaries(self) -> None:
        """After compaction: system records preserved, previous summaries preserved,
        new summary appended, regular chat records cleared."""
        records = [
            _system(0),
            _compaction_summary(1, content="Pass 1", turn_id="compaction-1"),
            _rec(sequence=2, turn_id="t1", record_type=SessionRecordType.USER_MESSAGE),
            _assistant_with_usage(3, turn_id="t1"),
            _terminal(4, turn_id="t1"),
        ]
        orch = _build_orchestrator(records)

        await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

        # Session should have been atomically replaced (not clear + append)
        orch._store.sessions.clear_session.assert_not_called()  # noqa: SLF001
        replace_call = orch._store.sessions.replace_session  # noqa: SLF001
        replace_call.assert_awaited_once()
        assert replace_call.call_args[0][0] == "s1"
        restored = replace_call.call_args[0][1]

        restored_types = [r.record_type for r in restored]

        # All SYSTEM_MESSAGE records preserved
        system_count = restored_types.count(SessionRecordType.SYSTEM_MESSAGE)
        assert system_count == 1

        # All previous COMPACTION_SUMMARY records preserved
        summary_records = [
            r for r in restored if r.record_type == SessionRecordType.COMPACTION_SUMMARY
        ]
        # 1 previous + 1 new = 2 total
        assert len(summary_records) == 2

        # The old summary content is preserved
        assert summary_records[0].payload["content"] == "Pass 1"

        # New summary is appended
        assert "[Session Compacted - Pass 2]" in summary_records[1].payload["content"]

        # Regular chat records (USER_MESSAGE, ASSISTANT_MESSAGE, TURN_TERMINAL)
        # are NOT in the restored set
        assert SessionRecordType.USER_MESSAGE not in restored_types
        assert SessionRecordType.ASSISTANT_MESSAGE not in restored_types
        assert SessionRecordType.TURN_TERMINAL not in restored_types

    @pytest.mark.asyncio
    async def test_first_compaction_no_previous_summaries(self) -> None:
        """First compaction with no prior summaries creates exactly one new summary."""
        records = [
            _system(0),
            _rec(sequence=1, turn_id="t1"),
            _assistant_with_usage(2, turn_id="t1"),
            _terminal(3, turn_id="t1"),
        ]
        orch = _build_orchestrator(records)

        await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

        orch._store.sessions.replace_session.assert_awaited_once()  # noqa: SLF001
        restored = orch._store.sessions.replace_session.call_args[0][1]  # noqa: SLF001

        # system + 1 new summary
        assert len(restored) == 2
        assert restored[0].record_type == SessionRecordType.SYSTEM_MESSAGE
        assert restored[1].record_type == SessionRecordType.COMPACTION_SUMMARY
        assert "[Session Compacted - Pass 1]" in restored[1].payload["content"]

    @pytest.mark.asyncio
    async def test_returns_early_when_no_service(self) -> None:
        """_compact_session is a no-op when compaction service is None."""
        records = [_rec(sequence=0)]
        orch = _build_orchestrator(records)
        orch._compaction_service = None  # noqa: SLF001

        await orch._compact_session("s1", "trace-1", "user-1")  # noqa: SLF001

        orch._store.sessions.replace_session.assert_not_called()  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_loads_records_when_not_passed(self) -> None:
        """When records kwarg is None, _compact_session loads from store."""
        records = [
            _system(0),
            _rec(sequence=1, turn_id="t1"),
            _terminal(2, turn_id="t1"),
        ]
        orch = _build_orchestrator(records)

        await orch._compact_session("s1", "trace-1", None)  # noqa: SLF001

        orch._store.sessions.read_session.assert_awaited_once_with("s1")  # noqa: SLF001
        orch._store.sessions.replace_session.assert_awaited_once()  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_returns_true_on_success(self) -> None:
        """_compact_session returns True after a successful compaction."""
        records = [
            _system(0),
            _rec(sequence=1, turn_id="t1"),
            _terminal(2, turn_id="t1"),
        ]
        orch = _build_orchestrator(records)

        result = await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

        assert result is True

    @pytest.mark.asyncio
    async def test_summarizer_input_excludes_prior_summaries_and_system(self) -> None:
        """The summarizer must receive raw chat only — no prior COMPACTION_SUMMARY
        records (which would cause re-summarization and drift) and no SYSTEM_MESSAGE
        records (the summarizer has its own system prompt)."""
        prior_summary = "[System Context Summary]\n[Session Compacted - Pass 1]\n\nOld stuff."
        records = [
            _system(0),
            _compaction_summary(1, content=prior_summary, turn_id="compaction-1"),
            _rec(
                sequence=2,
                turn_id="t1",
                record_type=SessionRecordType.USER_MESSAGE,
                payload={"message_id": "m-2", "content": "fresh user turn"},
            ),
            _assistant_with_usage(3, turn_id="t1"),
            _terminal(4, turn_id="t1"),
        ]
        orch = _build_orchestrator(records)

        await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

        summarize_mock = orch._compaction_service.summarize  # noqa: SLF001
        summarize_mock.assert_awaited_once()
        passed_messages = summarize_mock.call_args[0][0]

        def _flatten(msg: object) -> str:
            text = getattr(msg, "content", "") or ""
            for block in getattr(msg, "content_blocks", None) or []:
                if isinstance(block, dict) and block.get("type") == "text":
                    text += "\n" + block.get("text", "")
            return text

        joined = "\n".join(_flatten(m) for m in passed_messages)
        assert "[Session Compacted - Pass 1]" not in joined
        assert "[System Context Summary]" not in joined
        assert "system prompt" not in joined
        assert "fresh user turn" in joined

    @pytest.mark.asyncio
    async def test_returns_false_on_summarize_failure(self) -> None:
        """_compact_session returns False when summarize raises (graceful fallback)."""
        records = [
            _system(0),
            _rec(sequence=1, turn_id="t1"),
            _terminal(2, turn_id="t1"),
        ]
        orch = _build_orchestrator(records)
        orch._compaction_service.summarize.side_effect = RuntimeError("LLM unavailable")  # noqa: SLF001

        result = await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

        assert result is False
        orch._store.sessions.replace_session.assert_not_called()  # noqa: SLF001


# ---------------------------------------------------------------------------
# Compaction notifier tests – exercise the _run_turn wiring
# ---------------------------------------------------------------------------


def _make_run_turn_records() -> list[SessionRecord]:
    """Minimal session records that trigger compaction in _run_turn."""
    return [
        _system(0),
        _rec(sequence=1, turn_id="t1"),
        _terminal(2, turn_id="t1"),
    ]


def _build_event(session_id: str = "s1") -> MagicMock:
    event = MagicMock()
    event.session_id = session_id
    event.event_id = "evt-1"
    event.trace_id = "trace-1"
    event.user_id = "user-1"
    event.capabilities_override = None
    event.model_id_override = None
    event.text = "hello"
    event.voice = None
    event.attachment = None
    event.attachments = []
    event.metadata = {}
    return event


class TestCompactionNotifier:
    """Tests that the compaction_notifier callback is wired correctly in _run_turn."""

    def _build_orchestrator_for_run_turn(
        self,
        compact_return: bool,
    ) -> Orchestrator:
        """Build an orchestrator whose _compact_session and _run_turn_pydantic_ai
        are fully mocked so we can test notifier dispatch in isolation."""
        from assistant.core.orchestrator.models import OrchestratorResult

        records = _make_run_turn_records()
        orch = _build_orchestrator(records)

        # _should_compact_session → return records (compaction needed)
        orch._should_compact_session = AsyncMock(return_value=records)  # noqa: SLF001
        # _compact_session → return compact_return
        orch._compact_session = AsyncMock(return_value=compact_return)  # noqa: SLF001
        # replay_for_turn (called again after compaction) → same records
        orch._store.sessions.replay_for_turn = AsyncMock(return_value=records)  # noqa: SLF001
        # _run_turn_pydantic_ai → dummy result
        orch._run_turn_pydantic_ai = AsyncMock(  # noqa: SLF001
            return_value=OrchestratorResult(text="ok")
        )
        return orch

    @pytest.mark.asyncio
    async def test_notifier_called_after_successful_compaction(self) -> None:
        """compaction_notifier is awaited exactly once when _compact_session returns True."""
        orch = self._build_orchestrator_for_run_turn(compact_return=True)
        notifier = AsyncMock()
        event = _build_event()

        with (
            patch("assistant.core.orchestrator.service.set_trace_id"),
            patch("assistant.core.orchestrator.service.reset_trace_id"),
            patch("assistant.core.orchestrator.service.records_to_messages", return_value=[]),
            patch(
                "assistant.core.orchestrator.service.build_user_content_blocks",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch("assistant.core.orchestrator.service.extract_user_text", return_value="hello"),
            patch("assistant.core.orchestrator.service.gather_attachments", return_value=[]),
            patch("assistant.core.orchestrator.service.format_attachment_context", return_value=""),
            patch(
                "assistant.core.orchestrator.service.extract_raw_text_for_multimodal",
                return_value="hello",
            ),
        ):
            await orch._run_turn(event, compaction_notifier=notifier)  # noqa: SLF001

        notifier.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_notifier_not_called_on_summarize_failure(self) -> None:
        """compaction_notifier is NOT called when _compact_session returns False."""
        orch = self._build_orchestrator_for_run_turn(compact_return=False)
        notifier = AsyncMock()
        event = _build_event()

        with (
            patch("assistant.core.orchestrator.service.set_trace_id"),
            patch("assistant.core.orchestrator.service.reset_trace_id"),
            patch("assistant.core.orchestrator.service.records_to_messages", return_value=[]),
            patch(
                "assistant.core.orchestrator.service.build_user_content_blocks",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch("assistant.core.orchestrator.service.extract_user_text", return_value="hello"),
            patch("assistant.core.orchestrator.service.gather_attachments", return_value=[]),
            patch("assistant.core.orchestrator.service.format_attachment_context", return_value=""),
            patch(
                "assistant.core.orchestrator.service.extract_raw_text_for_multimodal",
                return_value="hello",
            ),
        ):
            await orch._run_turn(event, compaction_notifier=notifier)  # noqa: SLF001

        notifier.assert_not_awaited()


# ---------------------------------------------------------------------------
# keep_recent_turns tests
# ---------------------------------------------------------------------------


class TestKeepRecentTurns:
    @pytest.mark.asyncio
    async def test_keeps_last_n_turns_verbatim(self) -> None:
        """With keep_recent_turns=2, the last 2 complete turns survive
        compaction verbatim and only the older turns are summarized."""
        cfg = _make_compaction_config(keep_recent_turns=2)
        records = [
            _system(0),
            # turn t1 — should be summarized (older)
            _rec(sequence=1, turn_id="t1", payload={"message_id": "m-1", "content": "old q"}),
            _assistant_with_usage(2, turn_id="t1"),
            _terminal(3, turn_id="t1"),
            # turn t2 — should be summarized (older)
            _rec(sequence=4, turn_id="t2", payload={"message_id": "m-4", "content": "old q2"}),
            _assistant_with_usage(5, turn_id="t2"),
            _terminal(6, turn_id="t2"),
            # turn t3 — KEEP
            _rec(sequence=7, turn_id="t3", payload={"message_id": "m-7", "content": "recent q1"}),
            _assistant_with_usage(8, turn_id="t3"),
            _terminal(9, turn_id="t3"),
            # turn t4 — KEEP
            _rec(sequence=10, turn_id="t4", payload={"message_id": "m-10", "content": "recent q2"}),
            _assistant_with_usage(11, turn_id="t4"),
            _terminal(12, turn_id="t4"),
        ]
        orch = _build_orchestrator(records, compaction_config=cfg)

        await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

        # Summarizer only saw turns t1 and t2.
        summarize_mock = orch._compaction_service.summarize  # noqa: SLF001
        summarize_mock.assert_awaited_once()
        passed_messages = summarize_mock.call_args[0][0]

        def _flatten(msg: object) -> str:
            text = getattr(msg, "content", "") or ""
            for block in getattr(msg, "content_blocks", None) or []:
                if isinstance(block, dict) and block.get("type") == "text":
                    text += "\n" + block.get("text", "")
            return text

        joined = "\n".join(_flatten(m) for m in passed_messages)
        assert "old q" in joined
        assert "old q2" in joined
        assert "recent q1" not in joined
        assert "recent q2" not in joined

        # Restored session contains system + new summary + ALL records of t3, t4.
        restored = orch._store.sessions.replace_session.call_args[0][1]  # noqa: SLF001
        restored_turn_ids = {r.turn_id for r in restored}
        assert "t3" in restored_turn_ids
        assert "t4" in restored_turn_ids
        assert "t1" not in restored_turn_ids
        assert "t2" not in restored_turn_ids

        # Kept records appear AFTER the new summary in the restored list,
        # so their original sequences flow into future appends correctly.
        types_in_order = [r.record_type for r in restored]
        summary_idx = types_in_order.index(SessionRecordType.COMPACTION_SUMMARY)
        kept_indices = [i for i, r in enumerate(restored) if r.turn_id in {"t3", "t4"}]
        assert all(i > summary_idx for i in kept_indices)

    @pytest.mark.asyncio
    async def test_skips_when_all_turns_within_keep_window(self) -> None:
        """If keep_recent_turns covers every turn, _compact_session is a no-op
        rather than producing an empty summary."""
        cfg = _make_compaction_config(keep_recent_turns=5)
        records = [
            _system(0),
            _rec(sequence=1, turn_id="t1"),
            _assistant_with_usage(2, turn_id="t1"),
            _terminal(3, turn_id="t1"),
            _rec(sequence=4, turn_id="t2"),
            _assistant_with_usage(5, turn_id="t2"),
            _terminal(6, turn_id="t2"),
        ]
        orch = _build_orchestrator(records, compaction_config=cfg)

        result = await orch._compact_session(  # noqa: SLF001
            "s1", "trace-1", "user-1", records=records
        )

        assert result is False
        _summarizer(orch).assert_not_awaited()
        orch._store.sessions.replace_session.assert_not_called()  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_should_compact_requires_min_plus_keep_turns(self) -> None:
        """_should_compact_session must wait until there are enough turns to
        both summarize (min_turns_before_compact) AND keep (keep_recent_turns)."""
        cfg = _make_compaction_config(
            token_threshold=10_000,
            min_turns_before_compact=2,
            keep_recent_turns=3,
        )
        # 4 turns total — not enough (need 2 + 3 = 5).
        records = [
            _rec(sequence=0, turn_id="t1"),
            _assistant_with_usage(1, turn_id="t1", input_tokens=12_000, output_tokens=100),
            _terminal(2, turn_id="t1"),
            _rec(sequence=3, turn_id="t2"),
            _assistant_with_usage(4, turn_id="t2", input_tokens=12_000, output_tokens=100),
            _terminal(5, turn_id="t2"),
            _rec(sequence=6, turn_id="t3"),
            _assistant_with_usage(7, turn_id="t3", input_tokens=12_000, output_tokens=100),
            _terminal(8, turn_id="t3"),
            _rec(sequence=9, turn_id="t4"),
            _assistant_with_usage(10, turn_id="t4", input_tokens=12_000, output_tokens=100),
            _terminal(11, turn_id="t4"),
        ]
        orch = _build_orchestrator(records, compaction_config=cfg)
        assert await orch._should_compact_session("s1") is None  # noqa: SLF001

        # Add a 5th turn — now we have min(2) + keep(3) = 5, should trigger.
        records.extend(
            [
                _rec(sequence=12, turn_id="t5"),
                _assistant_with_usage(13, turn_id="t5", input_tokens=12_000, output_tokens=100),
                _terminal(14, turn_id="t5"),
            ]
        )
        orch._store.sessions.read_session = AsyncMock(return_value=records)  # noqa: SLF001
        assert await orch._should_compact_session("s1") is not None  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_kept_window_excludes_compaction_summaries(self) -> None:
        """The last-N window counts real turns only — prior compaction-* turns
        do not consume a slot."""
        cfg = _make_compaction_config(keep_recent_turns=2)
        records = [
            _system(0),
            _compaction_summary(1, content="Pass 1", turn_id="compaction-1"),
            # Older turn — should be summarized.
            _rec(sequence=2, turn_id="t1", payload={"message_id": "m-2", "content": "old"}),
            _assistant_with_usage(3, turn_id="t1"),
            _terminal(4, turn_id="t1"),
            # Recent — keep.
            _rec(sequence=5, turn_id="t2", payload={"message_id": "m-5", "content": "kept-a"}),
            _assistant_with_usage(6, turn_id="t2"),
            _terminal(7, turn_id="t2"),
            # Recent — keep.
            _rec(sequence=8, turn_id="t3", payload={"message_id": "m-8", "content": "kept-b"}),
            _assistant_with_usage(9, turn_id="t3"),
            _terminal(10, turn_id="t3"),
        ]
        orch = _build_orchestrator(records, compaction_config=cfg)

        await orch._compact_session("s1", "trace-1", "user-1", records=records)  # noqa: SLF001

        restored_turn_ids = {
            r.turn_id
            for r in orch._store.sessions.replace_session.call_args[0][1]  # noqa: SLF001
        }
        # Both real recent turns survive; the old turn does not.
        assert {"t2", "t3"} <= restored_turn_ids
        assert "t1" not in restored_turn_ids
        # Prior compaction summary is also preserved.
        assert "compaction-1" in restored_turn_ids


def _resolution_turn(sequence: int, confirmation_id: str) -> list[SessionRecord]:
    """A synthetic resolution turn as SessionConfirmationRecorder writes it."""
    turn_id = f"confirmation-{confirmation_id}"
    content = f'[[CONFIRMATION_RESOLVED]] {{"confirmation_id":"{confirmation_id}"}}'
    return [
        _rec(
            sequence=sequence,
            turn_id=turn_id,
            event_id=turn_id,
            payload={"message_id": f"msg-{turn_id}", "content": content},
        ),
        _rec(
            sequence=sequence + 1,
            turn_id=turn_id,
            event_id=f"terminal-{turn_id}",
            record_type=SessionRecordType.TURN_TERMINAL,
            payload={"status": TurnTerminalStatus.COMPLETED.value},
        ),
    ]


def _real_turn(sequence: int, turn_id: str, input_tokens: int = 1000) -> list[SessionRecord]:
    return [
        _rec(sequence=sequence, turn_id=turn_id),
        _assistant_with_usage(sequence + 1, turn_id=turn_id, input_tokens=input_tokens),
        _terminal(sequence + 2, turn_id=turn_id),
    ]


class TestConfirmationTurnsInCompaction:
    """N7: synthetic confirmation-<id> turns do not count toward compaction thresholds."""

    @pytest.mark.asyncio
    async def test_kept_window_counts_real_turns_only(self) -> None:
        cfg = _make_compaction_config(keep_recent_turns=2)
        records = [
            *_real_turn(0, "t1"),
            *_resolution_turn(3, "a" * 16),
            *_real_turn(5, "t2"),
            *_real_turn(8, "t3"),
            *_resolution_turn(11, "b" * 16),
            *_real_turn(13, "t4"),
            *_resolution_turn(16, "c" * 16),
        ]
        orch = _build_orchestrator(records, compaction_config=cfg)

        assert await orch._compact_session("s1", "t", "u", records=records)  # noqa: SLF001

        restored = orch._store.sessions.replace_session.call_args[0][1]  # noqa: SLF001
        restored_turn_ids = {r.turn_id for r in restored}
        # Same real turns as without the resolutions: the last two.
        assert restored_turn_ids & {"t1", "t2", "t3", "t4"} == {"t3", "t4"}
        # Resolutions inside the kept window are kept (and replayed); older ones are
        # summarized with their turns.
        assert f"confirmation-{'b' * 16}" in restored_turn_ids
        assert f"confirmation-{'c' * 16}" in restored_turn_ids
        assert f"confirmation-{'a' * 16}" not in restored_turn_ids
        replayed = [m.content for m in records_to_messages(restored)]
        assert sum(c.startswith("[[CONFIRMATION_RESOLVED]]") for c in replayed) == 2

    @pytest.mark.asyncio
    async def test_should_compact_does_not_count_resolution_turns(self) -> None:
        cfg = _make_compaction_config(min_turns_before_compact=2, keep_recent_turns=2)
        # 3 real turns (need 2 + 2 = 4) plus 3 resolutions: not enough real turns.
        records = [
            *_real_turn(0, "t1", input_tokens=12_000),
            *_resolution_turn(3, "a" * 16),
            *_real_turn(5, "t2", input_tokens=12_000),
            *_resolution_turn(8, "b" * 16),
            *_resolution_turn(10, "c" * 16),
            *_real_turn(12, "t3", input_tokens=12_000),
        ]
        orch = _build_orchestrator(records, compaction_config=cfg)
        assert await orch._should_compact_session("s1") is None  # noqa: SLF001

        records.extend(_real_turn(15, "t4", input_tokens=12_000))
        orch._store.sessions.read_session = AsyncMock(return_value=records)  # noqa: SLF001
        assert await orch._should_compact_session("s1") is not None  # noqa: SLF001


# ---------------------------------------------------------------------------
# compact_session (manual, on-demand) tests
# ---------------------------------------------------------------------------


class TestManualCompactSession:
    @staticmethod
    def _attach_session_ctx(orch: Orchestrator) -> MagicMock:
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=ctx)
        ctx.__aexit__ = AsyncMock(return_value=None)
        orch._session_factory.resume = AsyncMock(return_value=ctx)  # noqa: SLF001
        return ctx

    @pytest.mark.asyncio
    async def test_compacts_below_token_threshold_under_session_lock(self) -> None:
        # Far below token_threshold and min_turns_before_compact.
        records = [
            _system(0),
            _rec(sequence=1, turn_id="t1"),
            _assistant_with_usage(2, turn_id="t1", input_tokens=10, output_tokens=5),
        ]
        orch = _build_orchestrator(records)
        ctx = self._attach_session_ctx(orch)

        assert await orch._should_compact_session("s1") is None  # noqa: SLF001
        assert await orch.compact_session("s1", "trace-1", "u1") is True

        ctx.__aenter__.assert_awaited_once()
        ctx.__aexit__.assert_awaited_once()
        restored = orch._store.sessions.replace_session.call_args.args[1]  # noqa: SLF001
        assert [r.record_type for r in restored] == [
            SessionRecordType.SYSTEM_MESSAGE,
            SessionRecordType.COMPACTION_SUMMARY,
        ]

    @pytest.mark.asyncio
    async def test_bypasses_max_compactions_limit(self) -> None:
        records = [
            _system(0),
            _compaction_summary(1),
            _rec(sequence=2, turn_id="t1"),
            _assistant_with_usage(3, turn_id="t1"),
        ]
        orch = _build_orchestrator(
            records, compaction_config=_make_compaction_config(max_compactions=1)
        )
        self._attach_session_ctx(orch)

        # Automatic path is blocked by the limit, manual path is not.
        assert await orch._compact_session("s1", "trace-1", "u1") is False  # noqa: SLF001
        assert await orch.compact_session("s1", "trace-1", "u1") is True

        restored = orch._store.sessions.replace_session.call_args.args[1]  # noqa: SLF001
        assert [r.record_type for r in restored] == [
            SessionRecordType.SYSTEM_MESSAGE,
            SessionRecordType.COMPACTION_SUMMARY,
            SessionRecordType.COMPACTION_SUMMARY,
        ]
        assert "Pass 2" in restored[2].payload["content"]

    @pytest.mark.asyncio
    async def test_returns_false_when_disabled(self) -> None:
        orch = _build_orchestrator([], compaction_config=_make_compaction_config(enabled=False))
        orch._compaction_service = None  # noqa: SLF001
        orch._session_factory.resume = AsyncMock()  # noqa: SLF001

        assert orch.compaction_enabled is False
        assert await orch.compact_session("s1", "trace-1", "u1") is False
        orch._session_factory.resume.assert_not_awaited()  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_returns_false_when_everything_in_kept_window(self) -> None:
        records = [_rec(sequence=1, turn_id="t1"), _assistant_with_usage(2, turn_id="t1")]
        orch = _build_orchestrator(
            records, compaction_config=_make_compaction_config(keep_recent_turns=5)
        )
        self._attach_session_ctx(orch)

        assert await orch.compact_session("s1", "trace-1", "u1") is False
        orch._store.sessions.replace_session.assert_not_awaited()  # noqa: SLF001


# ---------------------------------------------------------------------------
# Replay drops unsummarized turns -> forced compaction, gap marker, staleness header
# (case study tg:239146894:f3c31ed2e1f7: context kept under the token threshold by
# the 50-record replay window, so dropped turns were never summarized). Replay is now
# limited by ``replay_token_budget`` (default 2 x token_threshold = 240k here).
# ---------------------------------------------------------------------------

_T0 = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)


def _tool_heavy_turn(
    start: int, index: int, result_chars: int = 0, context_tokens: int = 80_000
) -> list[SessionRecord]:
    """A complete turn with two tool calls: 6 model-facing records + terminal.
    Each tool result carries ``result_chars`` chars of output (~result_chars/2
    estimated tokens). By default the context it reports (80k) is well below
    the 120k threshold."""
    turn_id = f"t{index}"
    ts = _T0.replace(minute=index)
    records = [
        _rec(
            sequence=start,
            turn_id=turn_id,
            payload={"message_id": f"u-{index}", "content": f"request {index}"},
        )
    ]
    for k in range(2):
        call_id = f"c-{index}-{k}"
        records.append(
            _rec(
                sequence=start + 1 + 2 * k,
                turn_id=turn_id,
                record_type=SessionRecordType.ASSISTANT_TOOL_CALL,
                payload={
                    "message_id": f"tc-{call_id}",
                    "tool_call_id": call_id,
                    "tool_name": "shell_execute_readonly",
                    "arguments_json": "{}",
                },
            )
        )
        records.append(
            _rec(
                sequence=start + 2 + 2 * k,
                turn_id=turn_id,
                record_type=SessionRecordType.TOOL_RESULT,
                payload={
                    "message_id": f"tr-{call_id}",
                    "tool_call_id": call_id,
                    "tool_name": "shell_execute_readonly",
                    "result": {"out": "x" * result_chars} if result_chars else {"ok": True},
                },
            )
        )
    records.append(
        _assistant_with_usage(
            start + 5,
            turn_id=turn_id,
            input_tokens=300_000,
            last_request_input_tokens=context_tokens,
        )
    )
    records.append(_terminal(start + 6, turn_id=turn_id))
    return [r.model_copy(update={"timestamp": ts}) for r in records]


# Two 28k-char results: ~28k estimated tokens per turn, so 8 turns fit the 240k
# default replay budget and a 12-turn session drops 4 turns (24 records).
_HEAVY_RESULT_CHARS = 28_000


async def _seed_long_session(
    store: object,
    turns: int,
    summaries: int = 1,
    result_chars: int = 0,
    context_tokens: Callable[[int], int] | None = None,
) -> None:
    records = [_system(0)]
    for p in range(summaries):
        # Legacy summary: no harness header / written_at metadata.
        records.append(
            _compaction_summary(
                1 + p,
                content=f"[Session Compacted - Pass {p + 1}]\n\nOld summary {p + 1}.",
                turn_id=f"compaction-{p}",
            )
        )
    seq = 10
    for i in range(turns):
        records += _tool_heavy_turn(
            seq,
            i,
            result_chars=result_chars,
            context_tokens=context_tokens(i) if context_tokens else 80_000,
        )
        seq += 7
    await store.append_raw(records)  # type: ignore[attr-defined]


def _build_real_store_orchestrator(
    tmp_path: object, cfg: CompactionConfig
) -> tuple[Orchestrator, object]:
    from pathlib import Path

    from assistant.core.orchestrator.models import OrchestratorResult
    from assistant.store.filesystem.session import FilesystemSessionStore

    store = FilesystemSessionStore(Path(str(tmp_path)))
    orch = _build_orchestrator([], cfg)
    orch._store.sessions = store  # type: ignore[misc]  # noqa: SLF001
    orch._usage_service = None  # noqa: SLF001
    orch._detect_tool_mismatch = MagicMock(return_value=None)  # type: ignore[method-assign]  # noqa: SLF001
    orch._run_turn_pydantic_ai = AsyncMock(  # type: ignore[method-assign]  # noqa: SLF001
        return_value=OrchestratorResult(text="ok")
    )
    return orch, store


async def _run_turn_capture(orch: Orchestrator) -> list[str]:
    """Run one turn; return the text of every message sent to the model."""
    with (
        patch("assistant.core.orchestrator.service.set_trace_id"),
        patch("assistant.core.orchestrator.service.reset_trace_id"),
        patch(
            "assistant.core.orchestrator.service.build_user_content_blocks",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch("assistant.core.orchestrator.service.extract_user_text", return_value="next?"),
        patch("assistant.core.orchestrator.service.gather_attachments", return_value=[]),
        patch("assistant.core.orchestrator.service.format_attachment_context", return_value=""),
        patch(
            "assistant.core.orchestrator.service.extract_raw_text_for_multimodal",
            return_value="next?",
        ),
    ):
        await orch._run_turn(_build_event())  # noqa: SLF001
    messages = orch._run_turn_pydantic_ai.call_args.kwargs["messages"]  # type: ignore[attr-defined]  # noqa: SLF001
    return [m.content for m in messages if m.content]


def _summarizer(orch: Orchestrator) -> AsyncMock:
    return cast(AsyncMock, orch._compaction_service.summarize)  # type: ignore[union-attr]  # noqa: SLF001


def _case_study_config(**overrides: object) -> CompactionConfig:
    values: dict[str, object] = {
        "token_threshold": 120_000,
        "min_turns_before_compact": 5,
        "keep_recent_turns": 5,
        "max_compactions": 5,
    }
    values.update(overrides)
    return _make_compaction_config(**values)


class TestReplayDropForcesCompaction:
    @pytest.mark.asyncio
    async def test_force_skips_token_threshold_but_not_turn_count(self) -> None:
        cfg = _make_compaction_config(token_threshold=120_000, min_turns_before_compact=2)
        below = [
            _rec(sequence=0, turn_id="t1"),
            _assistant_with_usage(1, "t1", 1_000),
            _terminal(2, "t1"),
            _rec(sequence=3, turn_id="t2"),
            _assistant_with_usage(4, "t2", 1_000),
            _terminal(5, "t2"),
        ]
        orch = _build_orchestrator(below, cfg)
        assert await orch._should_compact_session("s1") is None  # noqa: SLF001
        assert await orch._should_compact_session("s1", force=True) is not None  # noqa: SLF001

        one_turn = below[:3]
        orch = _build_orchestrator(one_turn, cfg)
        assert await orch._should_compact_session("s1", force=True) is None  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_regression_many_turns_after_summary_under_threshold_compacts(
        self, tmp_path: object
    ) -> None:
        """12 complete tool-heavy turns after the last summary: replay (token budget)
        drops the oldest ones while the reported context (80k) stays under the 120k
        threshold. The turn must compact them first instead of dropping them silently."""
        cfg = _case_study_config()
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, result_chars=_HEAVY_RESULT_CHARS)
        # Precondition (the bug): the token threshold alone never fires.
        assert await orch._should_compact_session("s1") is None  # noqa: SLF001

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)

        summarize = _summarizer(orch)
        summarize.assert_awaited_once()
        summarized = "\n".join(str(m.content) for m in summarize.call_args.args[0])
        # The oldest (replay-dropped) turns are covered by the new summary.
        assert "request 0" in summarized and "request 6" in summarized
        assert "request 7" not in summarized  # last 5 turns kept verbatim

        events = [c.args[0] for c in mock_logger.warning.call_args_list]
        assert "replay.turns_dropped" in events
        dropped_call = next(
            c for c in mock_logger.warning.call_args_list if c.args[0] == "replay.turns_dropped"
        )
        assert dropped_call.kwargs["session_id"] == "s1"
        # Over the budget, replay drops down to the low watermark: 6 turns, not 4.
        assert dropped_call.kwargs["dropped_turns"] == 6
        assert dropped_call.kwargs["dropped_records"] == 36
        assert "replay.turns_dropped_after_compaction" not in events

        stored = await store.read_session("s1")  # type: ignore[attr-defined]
        summaries = [r for r in stored if r.record_type == SessionRecordType.COMPACTION_SUMMARY]
        assert len(summaries) == 2
        # The model sees the new summary with the harness header, and no gap.
        assert any(c.startswith("[Session summary, written ") for c in contents)
        assert not any(c.startswith("[Context gap") for c in contents)
        assert "request 7" in "\n".join(contents)

    @pytest.mark.asyncio
    async def test_limit_exhausted_does_not_compact_but_marks_gap(self, tmp_path: object) -> None:
        cfg = _case_study_config(max_compactions=1)
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, summaries=1, result_chars=_HEAVY_RESULT_CHARS)

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)

        _summarizer(orch).assert_not_awaited()
        events = [c.args[0] for c in mock_logger.warning.call_args_list]
        assert "replay.turns_dropped" in events
        assert "orchestrator.compaction_limit_reached" in events
        gap = [c for c in contents if c.startswith("[Context gap")]
        assert len(gap) == 1
        # Dropped down to the low watermark of the budget.
        assert "6 earlier turns (36 records" in gap[0]
        assert "not covered by any summary" in gap[0]
        assert "request 5" not in contents
        # Order: summary, then the marker, then the visible tail.
        old_summary = next(i for i, c in enumerate(contents) if "Old summary 1." in c)
        assert old_summary < contents.index(gap[0]) < contents.index("request 6")

    @pytest.mark.asyncio
    async def test_no_drop_below_threshold_does_not_compact(self, tmp_path: object) -> None:
        orch, store = _build_real_store_orchestrator(tmp_path, _case_study_config())
        await _seed_long_session(store, turns=6)  # 36 small records: fits the budget

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)

        _summarizer(orch).assert_not_awaited()
        events = [c.args[0] for c in mock_logger.warning.call_args_list]
        assert "replay.turns_dropped" not in events
        assert not any(c.startswith("[Context gap") for c in contents)


class TestTokenReplayBudget:
    @pytest.mark.asyncio
    async def test_tool_heavy_session_within_budget_replays_more_than_50_records(
        self, tmp_path: object
    ) -> None:
        """12 small tool-heavy turns are 72 model-facing records but a few thousand
        tokens: all of them are replayed, nothing is dropped, nothing is compacted."""
        orch, store = _build_real_store_orchestrator(tmp_path, _case_study_config())
        await _seed_long_session(store, turns=12)

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)

        _summarizer(orch).assert_not_awaited()
        events = [c.args[0] for c in mock_logger.warning.call_args_list]
        assert "replay.turns_dropped" not in events
        assert not any(c.startswith("[Context gap") for c in contents)
        assert all(f"request {i}" in contents for i in range(12))
        assert len(await orch._replay("s1")) > 50  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_token_threshold_triggers_compaction_before_replay_drops(
        self, tmp_path: object
    ) -> None:
        """Tool-heavy turns of ~10k estimated tokens each; the reported context grows
        with them (+25k system prompt and tools). After 12 turns the context (145k)
        exceeds the 120k threshold while the replay (~120k) is still within its budget
        (240k): compaction runs because of the threshold, not because of a replay drop."""
        orch, store = _build_real_store_orchestrator(tmp_path, _case_study_config())
        await _seed_long_session(
            store,
            turns=12,
            result_chars=10_000,
            context_tokens=lambda i: 25_000 + 10_000 * (i + 1),
        )
        assert _replay_gap(await orch._replay("s1")) is None  # noqa: SLF001
        assert await orch._should_compact_session("s1") is not None  # noqa: SLF001

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)

        summarize = _summarizer(orch)
        summarize.assert_awaited_once()
        summarized = "\n".join(str(m.content) for m in summarize.call_args.args[0])
        assert "request 0" in summarized and "request 6" in summarized
        assert "request 7" not in summarized
        warnings = [c.args[0] for c in mock_logger.warning.call_args_list]
        infos = [c.args[0] for c in mock_logger.info.call_args_list]
        assert "replay.turns_dropped" not in warnings
        assert "replay.turns_dropped_after_compaction" not in warnings
        assert "orchestrator.compaction_forced_by_replay_drop" not in infos
        assert not any(c.startswith("[Context gap") for c in contents)
        assert all(f"request {i}" in contents for i in range(7, 12))

    @pytest.mark.asyncio
    async def test_configured_replay_token_budget_is_used(self, tmp_path: object) -> None:
        # 150k explicit budget: 5 turns of ~28k estimated tokens fit, but over the budget
        # replay drops down to the low watermark (112.5k): 8 of 12 are dropped.
        cfg = _case_study_config(max_compactions=1, replay_token_budget=150_000)
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, result_chars=_HEAVY_RESULT_CHARS)

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)

        gap = [c for c in contents if c.startswith("[Context gap")]
        assert len(gap) == 1
        assert "8 earlier turns (48 records" in gap[0]
        dropped_call = next(
            c for c in mock_logger.warning.call_args_list if c.args[0] == "replay.turns_dropped"
        )
        assert dropped_call.kwargs["dropped_turns"] == 8
        assert dropped_call.kwargs["dropped_tokens"] > 8 * 28_000


class TestSummaryStalenessHeader:
    @pytest.mark.asyncio
    async def test_new_summary_has_harness_header_and_metadata(self) -> None:
        early = datetime(2026, 11, 27, 8, 0, tzinfo=UTC)
        last_ts = datetime(2026, 11, 27, 9, 15, tzinfo=UTC)
        records = [
            _rec(sequence=0, turn_id="t1"),
            _assistant_with_usage(1, turn_id="t1"),
            _terminal(2, turn_id="t1"),
            _rec(sequence=3, turn_id="t2"),
            _assistant_with_usage(4, turn_id="t2"),
            _terminal(5, turn_id="t2"),
        ]
        # The newest summarized record is not the last one by sequence.
        records = [
            r.model_copy(update={"timestamp": last_ts if r.sequence == 4 else early})
            for r in records
        ]
        orch = _build_orchestrator(records)
        written = datetime(2026, 11, 27, 9, 32, 44, tzinfo=UTC)

        with patch("assistant.core.orchestrator.service.datetime") as mock_dt:
            mock_dt.now.return_value = written
            assert await orch._compact_session("s1", "trace-1", None, records=records)  # noqa: SLF001

        replace = cast(AsyncMock, orch._store.sessions.replace_session)  # noqa: SLF001
        restored = replace.call_args[0][1]
        summary = next(r for r in restored if r.record_type == SessionRecordType.COMPACTION_SUMMARY)
        content = summary.payload["content"]
        assert content.startswith(
            "[Session summary, written 2026-11-27 09:32 UTC, covers history up to "
            "2026-11-27 09:15 UTC; facts may be outdated - verify external state"
        )
        assert "[Session Compacted - Pass 1]" in content
        assert content.endswith("Summary of conversation.")
        assert summary.payload["written_at"] == written.isoformat()
        assert summary.payload["covers_until"] == last_ts.isoformat()

    def test_legacy_summary_without_metadata_replays_unchanged(self) -> None:
        legacy = _compaction_summary(0, content="[Session Compacted - Pass 1]\n\nOld.")
        messages = records_to_messages([legacy])
        assert [m.content for m in messages] == ["[Session Compacted - Pass 1]\n\nOld."]


# ---------------------------------------------------------------------------
# Rolling structured summary (#138): the summarizer updates the current summary and
# replay shows only the newest one; legacy multi-summary sessions merge on the first
# rolling compaction.
# ---------------------------------------------------------------------------


def _summary_records(records: list[SessionRecord]) -> list[SessionRecord]:
    return [r for r in records if r.record_type == SessionRecordType.COMPACTION_SUMMARY]


class TestRollingSummary:
    @pytest.mark.asyncio
    async def test_legacy_summaries_merge_on_first_rolling_compaction(
        self, tmp_path: object
    ) -> None:
        cfg = _case_study_config(max_compactions=10)
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, summaries=2)
        before = await store.replay_for_turn("s1", 5000)  # type: ignore[attr-defined]
        # Until the first rolling compaction, replay keeps the legacy chain.
        assert [r.payload["content"] for r in _summary_records(before)] == [
            "[Session Compacted - Pass 1]\n\nOld summary 1.",
            "[Session Compacted - Pass 2]\n\nOld summary 2.",
        ]
        _summarizer(orch).return_value = "## Active work\n- merged state"

        assert await orch._compact_session("s1", "trace-1", None)  # noqa: SLF001

        previous = _summarizer(orch).call_args.kwargs["previous_summaries"]
        assert previous == [
            "[Session Compacted - Pass 1]\n\nOld summary 1.",
            "[Session Compacted - Pass 2]\n\nOld summary 2.",
        ]
        stored = await store.read_session("s1")  # type: ignore[attr-defined]
        # Older summaries stay in the file (history, /usage count, max_compactions).
        assert len(_summary_records(stored)) == 3
        replayed = _summary_records(await store.replay_for_turn("s1", 5000))  # type: ignore[attr-defined]
        assert len(replayed) == 1
        content = replayed[0].payload["content"]
        assert content.startswith("[Session summary, written ")
        assert "[Session Compacted - Pass 3]" in content
        assert content.endswith("## Active work\n- merged state")
        assert replayed[0].payload["rolling"] is True

    @pytest.mark.asyncio
    async def test_next_compaction_gets_only_latest_summary(self, tmp_path: object) -> None:
        cfg = _case_study_config(max_compactions=10)
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, summaries=2)
        _summarizer(orch).return_value = "rolling v1"
        assert await orch._compact_session("s1", "trace-1", None)  # noqa: SLF001
        seq = 1000
        more: list[SessionRecord] = []
        for i in range(20, 32):
            more += _tool_heavy_turn(seq, i)
            seq += 7
        await store.append_raw(more)  # type: ignore[attr-defined]
        _summarizer(orch).return_value = "rolling v2"

        assert await orch._compact_session("s1", "trace-2", None)  # noqa: SLF001

        previous = _summarizer(orch).call_args.kwargs["previous_summaries"]
        assert len(previous) == 1
        assert previous[0].endswith("rolling v1")
        stored = await store.read_session("s1")  # type: ignore[attr-defined]
        assert len(_summary_records(stored)) == 4
        replayed = _summary_records(await store.replay_for_turn("s1", 5000))  # type: ignore[attr-defined]
        assert [r.payload["content"].rsplit("\n", 1)[-1] for r in replayed] == ["rolling v2"]
        assert "[Session Compacted - Pass 4]" in replayed[0].payload["content"]

    @pytest.mark.asyncio
    async def test_turn_after_compaction_sees_only_latest_summary(self, tmp_path: object) -> None:
        cfg = _case_study_config(max_compactions=10)
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, summaries=2, result_chars=_HEAVY_RESULT_CHARS)
        _summarizer(orch).return_value = "rolling state"

        sent = await _run_turn_capture(orch)

        _summarizer(orch).assert_awaited_once()  # forced by the replay drop (#126)
        joined = "\n".join(str(c) for c in sent)
        assert "rolling state" in joined
        assert "Old summary 1." not in joined and "Old summary 2." not in joined

    @pytest.mark.asyncio
    async def test_first_compaction_has_no_previous_summaries(self) -> None:
        records = [
            _rec(sequence=0, turn_id="t1"),
            _assistant_with_usage(1, turn_id="t1"),
            _terminal(2, turn_id="t1"),
            _rec(sequence=3, turn_id="t2"),
            _assistant_with_usage(4, turn_id="t2"),
            _terminal(5, turn_id="t2"),
        ]
        orch = _build_orchestrator(records)

        assert await orch._compact_session("s1", "trace-1", None, records=records)  # noqa: SLF001

        assert _summarizer(orch).call_args.kwargs["previous_summaries"] == []

    @pytest.mark.asyncio
    async def test_interrupted_turn_reaches_summarizer_with_marker(self) -> None:
        from assistant.store.filesystem.replay import INTERRUPTED_TURN_MARKER

        records = [
            _rec(
                sequence=0,
                turn_id="t1",
                payload={"message_id": "m0", "content": "merge PR #9 and restart"},
            ),
            # t1 has no reply and no terminal: killed by a restart.
            _rec(sequence=1, turn_id="t2", payload={"message_id": "m1", "content": "status?"}),
            _assistant_with_usage(2, turn_id="t2"),
            _terminal(3, turn_id="t2"),
        ]
        orch = _build_orchestrator(records)

        assert await orch._compact_session("s1", "trace-1", None, records=records)  # noqa: SLF001

        contents = [m.content for m in _summarizer(orch).call_args.args[0]]
        index = contents.index("merge PR #9 and restart")
        assert contents[index + 1] == INTERRUPTED_TURN_MARKER

    @pytest.mark.asyncio
    async def test_second_compaction_input_is_kept_turns_plus_new_turns(
        self, tmp_path: object
    ) -> None:
        """Turns the first compaction kept (keep_recent_turns) are summarized by the
        second one; turns the first one already summarized are not sent again."""
        cfg = _case_study_config(max_compactions=10, keep_recent_turns=5)
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, summaries=0)  # t0..t11
        _summarizer(orch).return_value = "rolling v1"

        assert await orch._compact_session("s1", "trace-1", None)  # noqa: SLF001

        first_input = [m.content for m in _summarizer(orch).call_args_list[0].args[0]]
        assert {f"request {i}" for i in range(7)} <= set(first_input)  # t0..t6
        assert not {f"request {i}" for i in range(7, 12)} & set(first_input)  # kept: t7..t11

        more: list[SessionRecord] = []
        for i, seq in zip(range(20, 23), range(1000, 1021, 7), strict=True):
            more += _tool_heavy_turn(seq, i)
        await store.append_raw(more)  # type: ignore[attr-defined]
        _summarizer(orch).return_value = "rolling v2"

        assert await orch._compact_session("s1", "trace-2", None)  # noqa: SLF001

        second = _summarizer(orch).call_args_list[1]
        second_input = [m.content for m in second.args[0]]
        # t7..t9 were kept by the first compaction and now fall out of the window.
        assert {f"request {i}" for i in range(7, 10)} <= set(second_input)
        # Already summarized (t0..t6) and still kept (t10, t11, t20..t22): not in the input.
        already = {f"request {i}" for i in range(7)}
        still_kept = {f"request {i}" for i in (10, 11, 20, 21, 22)}
        assert not (already | still_kept) & set(second_input)
        assert len(second.kwargs["previous_summaries"]) == 1
        assert second.kwargs["previous_summaries"][0].endswith("rolling v1")

    @pytest.mark.asyncio
    async def test_max_compactions_still_counts_all_summaries(self, tmp_path: object) -> None:
        cfg = _case_study_config(max_compactions=3)
        orch, store = _build_real_store_orchestrator(tmp_path, cfg)
        await _seed_long_session(store, turns=12, summaries=2)
        assert await orch._compact_session("s1", "trace-1", None)  # noqa: SLF001
        seq = 1000
        more: list[SessionRecord] = []
        for i in range(20, 32):
            more += _tool_heavy_turn(seq, i)
            seq += 7
        await store.append_raw(more)  # type: ignore[attr-defined]

        # Three summaries in the file (two legacy + one rolling): the limit is reached.
        assert not await orch._compact_session("s1", "trace-2", None)  # noqa: SLF001
        # /compact still bypasses it.
        assert await orch._compact_session("s1", "trace-3", None, enforce_limit=False)  # noqa: SLF001
