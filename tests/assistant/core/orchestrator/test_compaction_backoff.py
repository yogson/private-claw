"""Summarizer-failure backoff for automatic compaction (issue #103, PR #126 finding 1).

A failing summarizer must not be called again on every turn: after a failure automatic
compaction waits (per session, exponential wall-time backoff, capped), replay behaves as
without compaction meanwhile, a success clears the backoff and ``/compact`` bypasses it.
"""

from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from assistant.core.orchestrator.compaction import SummaryTruncatedError
from assistant.core.orchestrator.compaction_backoff import (
    COMPACTION_BACKOFF_BASE_SECONDS,
    COMPACTION_BACKOFF_MAX_SECONDS,
    CompactionBackoffTracker,
    backoff_delay_seconds,
)
from assistant.core.orchestrator.models import OrchestratorResult
from assistant.core.orchestrator.service import Orchestrator
from assistant.core.session.metadata import CompactionBackoffState, SessionState
from assistant.store.models import SessionRecordType
from tests.assistant.core.orchestrator.test_compact_session import (
    _HEAVY_RESULT_CHARS,
    _assistant_with_usage,
    _build_event,
    _build_real_store_orchestrator,
    _case_study_config,
    _rec,
    _run_turn_capture,
    _seed_long_session,
    _summarizer,
    _system,
)

_START = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


class _Clock:
    def __init__(self, now: datetime = _START) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _with_clock(orch: Orchestrator) -> _Clock:
    clock = _Clock()
    orch._compaction_backoff = CompactionBackoffTracker(clock=clock)  # noqa: SLF001
    return clock


async def _failing_session(tmp_path: object) -> tuple[Orchestrator, Any, _Clock, AsyncMock]:
    """A long tool-heavy session whose replay drops turns (forced compaction) and a
    summarizer that fails."""
    orch, store = _build_real_store_orchestrator(tmp_path, _case_study_config())
    await _seed_long_session(store, turns=12, result_chars=_HEAVY_RESULT_CHARS)
    clock = _with_clock(orch)
    summarize = _summarizer(orch)
    summarize.side_effect = RuntimeError("anthropic 529 overloaded")
    return orch, store, clock, summarize


def _summary_count(records: list[Any]) -> int:
    return sum(1 for r in records if r.record_type == SessionRecordType.COMPACTION_SUMMARY)


def _events(mock_logger: MagicMock, level: str) -> list[str]:
    return [c.args[0] for c in getattr(mock_logger, level).call_args_list]


def _call(mock_logger: MagicMock, level: str, event: str) -> Any:
    return next(c for c in getattr(mock_logger, level).call_args_list if c.args[0] == event)


class TestBackoffSchedule:
    def test_delay_doubles_and_is_capped(self) -> None:
        assert backoff_delay_seconds(1) == COMPACTION_BACKOFF_BASE_SECONDS
        assert backoff_delay_seconds(2) == 2 * COMPACTION_BACKOFF_BASE_SECONDS
        assert backoff_delay_seconds(3) == 4 * COMPACTION_BACKOFF_BASE_SECONDS
        assert backoff_delay_seconds(50) == COMPACTION_BACKOFF_MAX_SECONDS
        assert backoff_delay_seconds(10_000) == COMPACTION_BACKOFF_MAX_SECONDS

    def test_tracker_blocks_until_retry_after(self) -> None:
        clock = _Clock()
        tracker = CompactionBackoffTracker(clock=clock)
        state = tracker.record_failure("s1", "boom")
        assert state.failures == 1
        assert state.retry_after == _START + timedelta(seconds=COMPACTION_BACKOFF_BASE_SECONDS)
        assert tracker.blocking("s1") == state
        assert tracker.blocking("other") is None
        clock.advance(COMPACTION_BACKOFF_BASE_SECONDS)
        assert tracker.blocking("s1") is None
        # The failure count is kept until a success: the next delay is longer.
        assert tracker.record_failure("s1", "boom").failures == 2
        # A success starts the schedule over.
        assert tracker.reset("s1") is True
        assert tracker.reset("s1") is False
        assert tracker.record_failure("s1", "boom").failures == 1

    def test_hydrate_does_not_override_known_session(self) -> None:
        tracker = CompactionBackoffTracker(clock=_Clock())
        tracker.record_failure("s1", "boom")
        tracker.reset("s1")
        stale = CompactionBackoffState(
            failures=3, retry_after=_START + timedelta(hours=1), last_failure_at=_START
        )
        tracker.hydrate("s1", stale)
        assert tracker.get("s1") is None
        tracker.hydrate("s2", stale)
        assert tracker.get("s2") == stale
        tracker.hydrate("s3", MagicMock())  # not a state: no backoff
        assert tracker.get("s3") is None

    def test_hydrate_clamps_retry_after_to_the_cap(self) -> None:
        tracker = CompactionBackoffTracker(clock=_Clock())
        far = CompactionBackoffState(
            failures=3, retry_after=_START + timedelta(days=365), last_failure_at=_START
        )
        tracker.hydrate("s1", far)
        clamped = tracker.get("s1")
        assert clamped is not None
        assert clamped.retry_after == _START + timedelta(seconds=COMPACTION_BACKOFF_MAX_SECONDS)
        assert clamped.failures == 3
        # Within the cap: kept as persisted.
        near = CompactionBackoffState(
            failures=1, retry_after=_START + timedelta(minutes=5), last_failure_at=_START
        )
        tracker.hydrate("s2", near)
        assert tracker.get("s2") == near


class TestSessionStatePersistence:
    def test_round_trip(self) -> None:
        backoff = CompactionBackoffState(
            failures=2,
            retry_after=_START + timedelta(minutes=10),
            last_failure_at=_START,
            last_reason="RuntimeError: boom",
        )
        state = SessionState(turn_count=4, compaction_backoff=backoff)
        restored = SessionState.from_dict(state.to_dict())
        assert restored.compaction_backoff == backoff
        assert restored.turn_count == 4

    def test_legacy_and_malformed_state_has_no_backoff(self) -> None:
        legacy = {"status": "active", "last_activity_at": _START.isoformat(), "turn_count": 1}
        assert SessionState.from_dict(legacy).compaction_backoff is None
        assert "compaction_backoff" not in SessionState.from_dict(legacy).to_dict()
        broken = {**legacy, "compaction_backoff": {"failures": "x"}}
        assert SessionState.from_dict(broken).compaction_backoff is None

    @pytest.mark.parametrize("failures", [1e400, float("inf"), float("-inf")])
    def test_overflowing_failures_read_as_no_backoff(self, failures: float) -> None:
        # ``1e400`` parses to ``inf`` in JSON; ``int(inf)`` raises OverflowError.
        raw = {
            "failures": failures,
            "retry_after": _START.isoformat(),
            "last_failure_at": _START.isoformat(),
        }
        assert CompactionBackoffState.from_dict(raw) is None
        state = {
            "status": "active",
            "last_activity_at": _START.isoformat(),
            "compaction_backoff": raw,
        }
        assert SessionState.from_dict(state).compaction_backoff is None


class TestAutomaticCompactionBackoff:
    @pytest.mark.asyncio
    async def test_failure_then_next_turn_skips_summarizer_and_still_replays(
        self, tmp_path: object
    ) -> None:
        orch, _store, _clock, summarize = await _failing_session(tmp_path)

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            await _run_turn_capture(orch)
        summarize.assert_awaited_once()
        warnings = _events(mock_logger, "warning")
        assert warnings.count("orchestrator.compaction_summarize_failed") == 1
        failed = _call(mock_logger, "warning", "orchestrator.compaction_summarize_failed")
        assert failed.kwargs["session_id"] == "s1"
        assert failed.kwargs["attempt"] == 1
        assert "529 overloaded" in failed.kwargs["error"]
        assert failed.kwargs["error_type"] == "RuntimeError"
        assert failed.kwargs["retry_in_seconds"] == COMPACTION_BACKOFF_BASE_SECONDS
        # First consecutive failure: stack trace attached for programming errors.
        assert isinstance(failed.kwargs["exc_info"], RuntimeError)
        assert (
            failed.kwargs["retry_after"]
            == (_START + timedelta(seconds=COMPACTION_BACKOFF_BASE_SECONDS)).isoformat()
        )
        # The failed compaction left the session as it was: no second drop warning.
        assert "replay.turns_dropped_after_compaction" not in warnings

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)
        summarize.assert_awaited_once()  # not retried on the next turn
        assert "orchestrator.compaction_summarize_failed" not in _events(mock_logger, "warning")
        skip = _call(mock_logger, "info", "orchestrator.compaction_backoff_skip")
        assert skip.kwargs["session_id"] == "s1"
        assert skip.kwargs["failures"] == 1
        assert skip.kwargs["forced"] is True
        assert "529 overloaded" in skip.kwargs["last_reason"]
        assert skip.kwargs["retry_in_seconds"] == COMPACTION_BACKOFF_BASE_SECONDS
        assert _events(mock_logger, "info").count("orchestrator.compaction_backoff_skip") == 1
        # Replay works as without compaction: token budget, low watermark, gap marker.
        gap = [c for c in contents if c.startswith("[Context gap")]
        assert len(gap) == 1
        assert "6 earlier turns (36 records" in gap[0]
        assert all(f"request {i}" in contents for i in range(6, 12))
        assert "request 5" not in contents

    @pytest.mark.asyncio
    async def test_retries_after_backoff_elapses_with_growing_delay(self, tmp_path: object) -> None:
        orch, _store, clock, summarize = await _failing_session(tmp_path)
        await _run_turn_capture(orch)
        clock.advance(COMPACTION_BACKOFF_BASE_SECONDS - 1)
        await _run_turn_capture(orch)
        assert summarize.await_count == 1

        clock.advance(1)
        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            await _run_turn_capture(orch)
        assert summarize.await_count == 2
        failed = _call(mock_logger, "warning", "orchestrator.compaction_summarize_failed")
        assert failed.kwargs["attempt"] == 2
        assert failed.kwargs["retry_in_seconds"] == 2 * COMPACTION_BACKOFF_BASE_SECONDS
        assert failed.kwargs["exc_info"] is None  # later failures stay one-line

        clock.advance(COMPACTION_BACKOFF_BASE_SECONDS)  # half of the new delay
        await _run_turn_capture(orch)
        assert summarize.await_count == 2

    @pytest.mark.asyncio
    async def test_success_resets_backoff(self, tmp_path: object) -> None:
        orch, store, clock, summarize = await _failing_session(tmp_path)
        await _run_turn_capture(orch)
        clock.advance(COMPACTION_BACKOFF_BASE_SECONDS)
        summarize.side_effect = None
        summarize.return_value = "Recovered summary."

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)
        assert summarize.await_count == 2
        compacted = _call(mock_logger, "info", "orchestrator.session_compacted")
        assert compacted.kwargs["backoff_cleared"] is True
        assert orch._compaction_backoff.get("s1") is None  # noqa: SLF001
        assert any("Recovered summary." in c for c in contents)
        assert not any(c.startswith("[Context gap") for c in contents)
        stored = await store.read_session("s1")
        assert _summary_count(stored) == 2

    @pytest.mark.asyncio
    async def test_empty_summary_is_a_failure(self, tmp_path: object) -> None:
        orch, store, _clock, summarize = await _failing_session(tmp_path)
        summarize.side_effect = None
        summarize.return_value = "   \n"

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)
        failed = _call(mock_logger, "warning", "orchestrator.compaction_summarize_failed")
        assert failed.kwargs["error_type"] == "EmptySummary"
        stored = await store.read_session("s1")
        assert _summary_count(stored) == 1
        assert any(c.startswith("[Context gap") for c in contents)

        await _run_turn_capture(orch)
        summarize.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_truncated_summary_is_a_failure_and_keeps_previous_summary(
        self, tmp_path: object
    ) -> None:
        """A summary cut off by max_tokens would supersede the previous one and lose
        its last sections: nothing is persisted, the previous summary is still
        replayed, and the backoff applies."""
        orch, store, _clock, summarize = await _failing_session(tmp_path)
        summarize.side_effect = SummaryTruncatedError("summary cut off at max_tokens=16384")
        before = await store.read_session("s1")

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            contents = await _run_turn_capture(orch)

        failed = _call(mock_logger, "warning", "orchestrator.compaction_summarize_failed")
        assert failed.kwargs["reason"] == "truncated"
        assert failed.kwargs["error_type"] == "SummaryTruncatedError"
        assert failed.kwargs["attempt"] == 1
        assert failed.kwargs["exc_info"] is None  # expected condition, no stack trace
        assert orch._compaction_backoff.get("s1") is not None  # noqa: SLF001
        stored = await store.read_session("s1")
        assert _summary_count(stored) == _summary_count(before) == 1
        assert [r.payload.get("content") for r in stored] == [
            r.payload.get("content") for r in before
        ]
        assert any("Old summary 1." in c for c in contents)  # previous summary replayed

        await _run_turn_capture(orch)
        summarize.assert_awaited_once()  # backed off

    @pytest.mark.asyncio
    async def test_threshold_path_is_backed_off_too(self) -> None:
        """No replay drop, context above the token threshold: still no retry while
        backing off."""
        from tests.assistant.core.orchestrator.test_compact_session import (
            _build_orchestrator,
            _make_compaction_config,
            _terminal,
        )

        records = [_system(0)]
        for i in range(4):
            records += [
                _rec(sequence=3 * i + 1, turn_id=f"t{i}"),
                _assistant_with_usage(3 * i + 2, turn_id=f"t{i}", input_tokens=50_000),
                _terminal(3 * i + 3, turn_id=f"t{i}"),
            ]
        orch = _build_orchestrator(records, _make_compaction_config(token_threshold=10_000))
        _with_clock(orch)
        orch._store.sessions.replay_for_turn = AsyncMock(  # type: ignore[method-assign]  # noqa: SLF001
            return_value=records
        )
        orch._detect_tool_mismatch = MagicMock(return_value=None)  # type: ignore[method-assign]  # noqa: SLF001
        orch._run_turn_pydantic_ai = AsyncMock(  # type: ignore[method-assign]  # noqa: SLF001
            return_value=OrchestratorResult(text="ok")
        )
        summarize = _summarizer(orch)
        summarize.side_effect = TimeoutError("summarizer timed out")

        await _run_turn_capture(orch)
        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            await _run_turn_capture(orch)
        summarize.assert_awaited_once()
        skip = _call(mock_logger, "info", "orchestrator.compaction_backoff_skip")
        assert skip.kwargs["forced"] is False
        assert "TimeoutError" in skip.kwargs["last_reason"]


def _real_state_ctx(orch: Orchestrator, state: SessionState) -> MagicMock:
    ctx = MagicMock()
    ctx.session_id = "s1"
    ctx.state = state
    ctx.__aenter__ = AsyncMock(return_value=ctx)
    ctx.__aexit__ = AsyncMock(return_value=None)
    factory = MagicMock()
    factory.resume = AsyncMock(return_value=ctx)
    factory.persist_state = AsyncMock(return_value=True)
    orch._session_factory = factory  # noqa: SLF001
    return ctx


class TestManualCompactBypassesBackoff:
    @pytest.mark.asyncio
    async def test_compact_runs_during_backoff_and_failure_still_counts(
        self, tmp_path: object
    ) -> None:
        orch, store, _clock, summarize = await _failing_session(tmp_path)
        await _run_turn_capture(orch)
        assert orch._compaction_backoff.blocking("s1") is not None  # noqa: SLF001
        state = SessionState()
        _real_state_ctx(orch, state)

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            assert await orch.compact_session("s1", "trace-2", "u1") is False
        assert summarize.await_count == 2
        failed = _call(mock_logger, "warning", "orchestrator.compaction_summarize_failed")
        assert failed.kwargs["attempt"] == 2
        assert failed.kwargs["manual"] is True
        # The longer backoff is persisted with the session state.
        assert state.compaction_backoff is not None
        assert state.compaction_backoff.failures == 2
        persist_state = orch._session_factory.persist_state  # noqa: SLF001
        cast(AsyncMock, persist_state).assert_awaited_once()

        summarize.side_effect = None
        summarize.return_value = "Manual summary."
        assert await orch.compact_session("s1", "trace-3", "u1") is True
        assert summarize.await_count == 3
        assert orch._compaction_backoff.get("s1") is None  # noqa: SLF001
        assert state.compaction_backoff is None
        stored = await store.read_session("s1")
        assert any(
            "Manual summary." in str(r.payload.get("content", ""))
            for r in stored
            if r.record_type == SessionRecordType.COMPACTION_SUMMARY
        )


class TestBackoffSurvivesRestart:
    @staticmethod
    async def _execute_turn(orch: Orchestrator) -> None:
        idempotency = MagicMock()
        idempotency.build_key = MagicMock(return_value="k")
        idempotency.check_and_register = AsyncMock(return_value=(False, None))
        orch._idempotency = idempotency  # noqa: SLF001
        event = _build_event()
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
            await orch.execute_turn(event)

    @pytest.mark.asyncio
    async def test_persisted_backoff_is_honoured_by_a_new_process(self, tmp_path: object) -> None:
        orch, _store, clock, summarize = await _failing_session(tmp_path)
        state = SessionState()
        _real_state_ctx(orch, state)
        await self._execute_turn(orch)
        summarize.assert_awaited_once()
        assert state.compaction_backoff is not None
        persisted = state.to_dict()  # what the metadata store wrote at turn end

        # "Restart": a fresh orchestrator over the same session store and metadata.
        orch2, _ = _build_real_store_orchestrator(tmp_path, _case_study_config())
        clock2 = _Clock(clock.now + timedelta(seconds=60))
        orch2._compaction_backoff = CompactionBackoffTracker(clock=clock2)  # noqa: SLF001
        summarize2 = _summarizer(orch2)
        state2 = SessionState.from_dict(persisted)
        _real_state_ctx(orch2, state2)

        with patch("assistant.core.orchestrator.service.logger") as mock_logger:
            await self._execute_turn(orch2)
        summarize2.assert_not_awaited()
        assert "orchestrator.compaction_backoff_skip" in _events(mock_logger, "info")

        # Once the persisted retry time passes, the new process retries (and succeeds).
        clock2.advance(COMPACTION_BACKOFF_BASE_SECONDS)
        await self._execute_turn(orch2)
        summarize2.assert_awaited_once()
        assert state2.compaction_backoff is None
