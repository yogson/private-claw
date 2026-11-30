"""Tests for session replay logic (build_replay and FilesystemSessionStore.replay_for_turn)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from assistant.store.filesystem.replay import (
    INTERRUPTED_TURN_MARKER,
    REPLAY_TOKEN_LOW_WATERMARK,
    build_replay,
    current_compaction_summaries,
    estimate_record_tokens,
    model_facing_turn_records,
)
from assistant.store.filesystem.session import FilesystemSessionStore
from assistant.store.models import (
    REPLAY_GAP_PAYLOAD_KEY,
    REPLAY_INTERRUPTED_PAYLOAD_KEY,
    ROLLING_SUMMARY_PAYLOAD_KEY,
    SessionRecord,
    SessionRecordType,
    SystemMessageScope,
    TurnTerminalStatus,
)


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


def _terminal(
    session_id: str = "s1",
    sequence: int = 99,
    turn_id: str = "t1",
    status: TurnTerminalStatus = TurnTerminalStatus.COMPLETED,
) -> SessionRecord:
    return _rec(
        session_id=session_id,
        sequence=sequence,
        turn_id=turn_id,
        record_type=SessionRecordType.TURN_TERMINAL,
        payload={"status": status.value},
    )


def _system(
    sequence: int,
    scope: SystemMessageScope = SystemMessageScope.SESSION,
    turn_id: str = "t0",
) -> SessionRecord:
    return _rec(
        sequence=sequence,
        turn_id=turn_id,
        record_type=SessionRecordType.SYSTEM_MESSAGE,
        payload={
            "message_id": f"sys-{sequence}",
            "content": "system prompt",
            "scope": scope.value,
        },
    )


# ---------------------------------------------------------------------------
# build_replay – unit tests (pure function)
# ---------------------------------------------------------------------------


def test_empty_records_returns_empty() -> None:
    assert build_replay([], budget=10) == []


def test_incomplete_turn_without_user_message_excluded() -> None:
    """Turns with neither a turn_terminal nor a user_message are not replayed."""
    records = [
        _rec(sequence=0, turn_id="t1", record_type=SessionRecordType.ASSISTANT_MESSAGE),
        _rec(sequence=1, turn_id="t1", record_type=SessionRecordType.TURN_SUMMARY),
    ]
    result = build_replay(records, budget=20)
    assert result == []


def _is_interrupted_marker(record: SessionRecord) -> bool:
    return (
        record.record_type == SessionRecordType.ASSISTANT_MESSAGE
        and record.payload.get(REPLAY_INTERRUPTED_PAYLOAD_KEY) is True
        and record.payload["content"] == INTERRUPTED_TURN_MARKER
    )


def test_in_flight_turn_user_message_replayed_with_interrupted_marker() -> None:
    """A turn with only its turn-start user_message (no terminal yet: crashed, killed by
    a restart, or still running) keeps the user message, marked as unanswered."""
    records = [
        _rec(sequence=0, turn_id="t1", payload={"message_id": "u1", "content": "first"}),
        _rec(sequence=1, turn_id="t1", record_type=SessionRecordType.ASSISTANT_MESSAGE),
        _terminal(sequence=2, turn_id="t1"),
        _rec(sequence=3, turn_id="t2", payload={"message_id": "u2", "content": "lost reply"}),
    ]
    result = build_replay(records, budget=20)
    assert [r.turn_id for r in result] == ["t1", "t1", "t2", "t2"]
    user, marker = result[2:]
    assert user.payload["content"] == "lost reply"
    assert _is_interrupted_marker(marker)
    assert marker.turn_id == "t2"
    assert not any(_is_interrupted_marker(r) for r in result[:2])


def test_recovered_interrupted_turn_replays_exactly_like_the_in_flight_one() -> None:
    """Startup recovery closes the abandoned turn with an ``interrupted`` terminal: the
    replay is unchanged, so the prompt-cache prefix survives the restart."""
    in_flight = [
        _rec(sequence=0, turn_id="t1", payload={"message_id": "u1", "content": "lost reply"}),
    ]
    recovered = [
        *in_flight,
        _terminal(sequence=1, turn_id="t1", status=TurnTerminalStatus.INTERRUPTED),
    ]
    before = build_replay(in_flight, budget=20)
    after = build_replay(recovered, budget=20)
    assert after == before
    assert len(after) == 2 and _is_interrupted_marker(after[1])


def test_turn_completed_without_reply_is_not_marked_interrupted() -> None:
    """Confirmation resolutions are complete turns with no assistant reply on purpose."""
    records = [
        _rec(sequence=0, turn_id="confirmation-c1"),
        _terminal(sequence=1, turn_id="confirmation-c1"),
    ]
    result = build_replay(records, budget=20)
    assert [r.record_type for r in result] == [SessionRecordType.USER_MESSAGE]


def test_interrupted_turn_with_a_reply_is_not_marked() -> None:
    """A recovered turn whose reply was persisted (only the terminal write was lost)
    replays as is."""
    records = [
        _rec(sequence=0, turn_id="t1"),
        _rec(sequence=1, turn_id="t1", record_type=SessionRecordType.ASSISTANT_MESSAGE),
        _terminal(sequence=2, turn_id="t1", status=TurnTerminalStatus.INTERRUPTED),
    ]
    result = build_replay(records, budget=20)
    assert [r.record_type for r in result] == [
        SessionRecordType.USER_MESSAGE,
        SessionRecordType.ASSISTANT_MESSAGE,
    ]
    assert not any(_is_interrupted_marker(r) for r in result)


def test_interrupted_turn_is_dropped_whole_by_the_budget() -> None:
    """The marker belongs to its turn: the budget drops both or neither."""
    records = [
        _rec(sequence=0, turn_id="t1"),
        _rec(sequence=1, turn_id="t2"),
        _rec(sequence=2, turn_id="t2", record_type=SessionRecordType.ASSISTANT_MESSAGE),
        _terminal(sequence=3, turn_id="t2"),
    ]
    result = build_replay(records, budget=3)
    gap, *tail = result
    assert gap.payload[REPLAY_GAP_PAYLOAD_KEY]["dropped_turns"] == 1
    assert gap.payload[REPLAY_GAP_PAYLOAD_KEY]["dropped_records"] == 2
    assert [r.turn_id for r in tail] == ["t2", "t2"]


def test_complete_turn_included() -> None:
    records = [
        _rec(sequence=0, turn_id="t1"),
        _rec(sequence=1, turn_id="t1", record_type=SessionRecordType.ASSISTANT_MESSAGE),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    assert len(result) == 2
    assert all(r.turn_id == "t1" for r in result)
    types = {r.record_type for r in result}
    assert SessionRecordType.TURN_TERMINAL not in types


def test_turn_summary_excluded() -> None:
    records = [
        _rec(sequence=0, turn_id="t1"),
        _rec(
            sequence=1,
            turn_id="t1",
            record_type=SessionRecordType.TURN_SUMMARY,
            payload={"summary_text": "summary"},
        ),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    assert all(r.record_type != SessionRecordType.TURN_SUMMARY for r in result)


def test_session_system_message_prepended() -> None:
    records = [
        _system(sequence=0),
        _rec(sequence=1, turn_id="t1"),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    assert result[0].record_type == SessionRecordType.SYSTEM_MESSAGE
    assert result[0].payload["scope"] == SystemMessageScope.SESSION.value


def test_only_latest_session_system_message_included() -> None:
    records = [
        _system(sequence=0, scope=SystemMessageScope.SESSION),
        _system(sequence=1, scope=SystemMessageScope.SESSION),
        _rec(sequence=2, turn_id="t1"),
        _terminal(sequence=3, turn_id="t1"),
    ]
    system_msgs = [
        r
        for r in build_replay(records, budget=20)
        if r.record_type == SessionRecordType.SYSTEM_MESSAGE
    ]
    assert len(system_msgs) == 1
    assert system_msgs[0].sequence == 1


def test_turn_scope_system_message_included_in_turn() -> None:
    records = [
        _system(sequence=0, scope=SystemMessageScope.TURN, turn_id="t1"),
        _rec(sequence=1, turn_id="t1"),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    types = [r.record_type for r in result]
    assert SessionRecordType.SYSTEM_MESSAGE in types


def test_open_tool_call_excluded() -> None:
    """assistant_tool_call without a matching tool_result must not appear in replay."""
    records = [
        _rec(
            sequence=0,
            turn_id="t1",
            record_type=SessionRecordType.ASSISTANT_TOOL_CALL,
            payload={
                "message_id": "m0",
                "tool_call_id": "call-open",
                "tool_name": "my_tool",
                "arguments_json": "{}",
            },
        ),
        _terminal(sequence=1, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    assert all(r.record_type != SessionRecordType.ASSISTANT_TOOL_CALL for r in result)


def test_orphan_tool_result_excluded() -> None:
    records = [
        _rec(sequence=0, turn_id="t1"),
        _rec(
            sequence=1,
            turn_id="t1",
            record_type=SessionRecordType.TOOL_RESULT,
            payload={"message_id": "m1", "tool_call_id": "no-call", "tool_name": "x"},
        ),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    assert all(r.record_type != SessionRecordType.TOOL_RESULT for r in result)


def test_malformed_tool_records_without_tool_call_id_excluded() -> None:
    """Records missing tool_call_id must not form a phantom pair and must be excluded."""
    records = [
        _rec(
            sequence=0,
            turn_id="t1",
            record_type=SessionRecordType.ASSISTANT_TOOL_CALL,
            payload={"message_id": "m0", "tool_name": "my_tool", "arguments_json": "{}"},
        ),
        _rec(
            sequence=1,
            turn_id="t1",
            record_type=SessionRecordType.TOOL_RESULT,
            payload={"message_id": "m1", "tool_name": "my_tool", "result": "ok"},
        ),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    assert all(r.record_type != SessionRecordType.ASSISTANT_TOOL_CALL for r in result)
    assert all(r.record_type != SessionRecordType.TOOL_RESULT for r in result)


def test_matched_tool_call_and_result_both_included() -> None:
    records = [
        _rec(
            sequence=0,
            turn_id="t1",
            record_type=SessionRecordType.ASSISTANT_TOOL_CALL,
            payload={
                "message_id": "m0",
                "tool_call_id": "call-1",
                "tool_name": "my_tool",
                "arguments_json": "{}",
            },
        ),
        _rec(
            sequence=1,
            turn_id="t1",
            record_type=SessionRecordType.TOOL_RESULT,
            payload={
                "message_id": "m1",
                "tool_call_id": "call-1",
                "tool_name": "my_tool",
                "result": "ok",
            },
        ),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    types = [r.record_type for r in result]
    assert SessionRecordType.ASSISTANT_TOOL_CALL in types
    assert SessionRecordType.TOOL_RESULT in types


def test_budget_drops_oldest_turn_first() -> None:
    """When 2 complete turns exist and budget only fits 1, the oldest is dropped."""
    records = [
        _rec(sequence=0, turn_id="t1"),
        _terminal(sequence=1, turn_id="t1"),
        _rec(sequence=2, turn_id="t2"),
        _terminal(sequence=3, turn_id="t2"),
    ]
    result = build_replay(records, budget=1)
    # The gap marker for the dropped t1 is not counted against the budget.
    assert [r.turn_id for r in result if REPLAY_GAP_PAYLOAD_KEY not in r.payload] == ["t2"]


def test_budget_zero_returns_empty() -> None:
    records = [
        _rec(sequence=0, turn_id="t1"),
        _terminal(sequence=1, turn_id="t1"),
    ]
    assert build_replay(records, budget=0) == []


def test_budget_zero_with_session_system_message_returns_empty() -> None:
    """Session system message must not leak into result when budget is 0."""
    records = [
        _system(sequence=0),
        _rec(sequence=1, turn_id="t1"),
        _terminal(sequence=2, turn_id="t1"),
    ]
    assert build_replay(records, budget=0) == []


def test_deterministic_output() -> None:
    """Same input and budget always produce the same output."""
    records = [
        _rec(sequence=0, turn_id="t1"),
        _terminal(sequence=1, turn_id="t1"),
    ]
    r1 = build_replay(records, budget=10)
    r2 = build_replay(records, budget=10)
    assert [r.sequence for r in r1] == [r.sequence for r in r2]


def test_ordering_preserved() -> None:
    """Records within a turn are returned in sequence order."""
    records = [
        _rec(sequence=0, turn_id="t1"),
        _rec(sequence=1, turn_id="t1", record_type=SessionRecordType.ASSISTANT_MESSAGE),
        _terminal(sequence=2, turn_id="t1"),
    ]
    result = build_replay(records, budget=20)
    assert result[0].sequence == 0
    assert result[1].sequence == 1


def test_multiple_complete_turns_ordered() -> None:
    records = [
        _rec(sequence=0, turn_id="t1"),
        _terminal(sequence=1, turn_id="t1"),
        _rec(sequence=2, turn_id="t2"),
        _terminal(sequence=3, turn_id="t2"),
    ]
    result = build_replay(records, budget=20)
    seqs = [r.sequence for r in result]
    assert seqs == sorted(seqs)


def test_incomplete_turn_mixed_with_complete() -> None:
    """Of an incomplete turn, only matched tool pairs are replayed (no open calls)."""
    records = [
        _rec(sequence=0, turn_id="t1"),
        _terminal(sequence=1, turn_id="t1"),
        _rec(sequence=2, turn_id="t2"),
        _rec(
            sequence=3,
            turn_id="t2",
            record_type=SessionRecordType.ASSISTANT_TOOL_CALL,
            payload={"tool_call_id": "open", "tool_name": "x", "arguments_json": "{}"},
        ),
    ]
    result = build_replay(records, budget=20)
    assert [r.turn_id for r in result] == ["t1", "t2", "t2"]
    assert result[1].record_type == SessionRecordType.USER_MESSAGE
    assert _is_interrupted_marker(result[2])


# ---------------------------------------------------------------------------
# FilesystemSessionStore.replay_for_turn – integration
# ---------------------------------------------------------------------------


@pytest.fixture
def sessions_dir(tmp_path: Path) -> Path:
    return tmp_path / "sessions"


@pytest.fixture
def session_store(sessions_dir: Path) -> FilesystemSessionStore:
    return FilesystemSessionStore(sessions_dir)


@pytest.mark.asyncio
async def test_replay_for_turn_empty_session(session_store: FilesystemSessionStore) -> None:
    result = await session_store.replay_for_turn("no-session", budget=20)
    assert result == []


@pytest.mark.asyncio
async def test_replay_for_turn_complete_turn(session_store: FilesystemSessionStore) -> None:
    await session_store.append(
        [
            _rec(session_id="s1", sequence=0, turn_id="t1", event_id="e0"),
            _terminal(session_id="s1", sequence=1, turn_id="t1"),
        ]
    )
    result = await session_store.replay_for_turn("s1", budget=20)
    assert len(result) == 1
    assert result[0].record_type == SessionRecordType.USER_MESSAGE


@pytest.mark.asyncio
async def test_replay_for_turn_budget_enforced(session_store: FilesystemSessionStore) -> None:
    await session_store.append_raw(
        [
            _rec(session_id="s1", sequence=0, turn_id="t1", event_id="e0"),
            _terminal(session_id="s1", sequence=1, turn_id="t1"),
            _rec(session_id="s1", sequence=2, turn_id="t2", event_id="e2"),
            _terminal(session_id="s1", sequence=3, turn_id="t2"),
        ]
    )
    result = await session_store.replay_for_turn("s1", budget=1)
    assert [r.turn_id for r in result if REPLAY_GAP_PAYLOAD_KEY not in r.payload] == ["t2"]


# ---------------------------------------------------------------------------
# Gap marker: dropped (unsummarized) turns are never omitted silently
# ---------------------------------------------------------------------------


def _summary(sequence: int) -> SessionRecord:
    return _rec(
        sequence=sequence,
        turn_id=f"compaction-{sequence}",
        record_type=SessionRecordType.COMPACTION_SUMMARY,
        payload={"message_id": f"sum-{sequence}", "content": "summary", "scope": "session"},
    )


def _turn(start: int, turn_id: str, ts: datetime) -> list[SessionRecord]:
    """A complete 3-record model-facing turn (user, assistant, terminal) at ``ts``."""
    records = [
        _rec(sequence=start, turn_id=turn_id),
        _rec(
            sequence=start + 1,
            turn_id=turn_id,
            record_type=SessionRecordType.ASSISTANT_MESSAGE,
            payload={"message_id": f"a-{start}", "content": "answer"},
        ),
        _terminal(sequence=start + 2, turn_id=turn_id),
    ]
    return [r.model_copy(update={"timestamp": ts}) for r in records]


def test_gap_marker_inserted_between_summaries_and_tail_when_turns_dropped() -> None:
    base = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)
    records = [_system(0), _summary(1)]
    for i in range(6):
        records += _turn(10 + 3 * i, f"t{i}", base.replace(minute=10 * i))
    # system + summary + 2 turns x 2 model records = 6: turns t0..t3 are dropped.
    result = build_replay(records, budget=6)

    gaps = [r for r in result if REPLAY_GAP_PAYLOAD_KEY in r.payload]
    assert len(gaps) == 1
    gap = gaps[0]
    assert result.index(gap) == 2  # right after system message and summaries
    assert gap.record_type == SessionRecordType.USER_MESSAGE
    # Each dropped turn: "test" (2 + 8 overhead) + "answer" (3 + 8) = 21 estimated tokens.
    assert gap.payload[REPLAY_GAP_PAYLOAD_KEY] == {
        "dropped_turns": 4,
        "dropped_records": 8,
        "dropped_tokens": 84,
    }
    content = gap.payload["content"]
    assert "4 earlier turns (8 records" in content
    assert "not covered by any summary" in content
    assert "2026-11-27 09:00 UTC to 2026-11-27 09:30 UTC" in content
    # The marker never evicts a turn: t4 and t5 are kept in full.
    assert [r.turn_id for r in result[3:]] == ["t4", "t4", "t5", "t5"]


def test_no_gap_marker_when_nothing_dropped() -> None:
    base = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)
    records = [_summary(0)] + _turn(1, "t1", base) + _turn(4, "t2", base)
    result = build_replay(records, budget=50)
    assert not any(REPLAY_GAP_PAYLOAD_KEY in r.payload for r in result)


# ---------------------------------------------------------------------------
# Token budget: replay is limited by estimated tokens, not by record count
# ---------------------------------------------------------------------------


def _tool_turn(start: int, turn_id: str, result_chars: int = 0) -> list[SessionRecord]:
    """A complete turn with 4 tool calls: 10 model-facing records + terminal."""
    records = [
        _rec(
            sequence=start,
            turn_id=turn_id,
            payload={"message_id": f"u-{start}", "content": f"request {turn_id}"},
        )
    ]
    seq = start + 1
    for k in range(4):
        call_id = f"{turn_id}-c{k}"
        records.append(
            _rec(
                sequence=seq,
                turn_id=turn_id,
                record_type=SessionRecordType.ASSISTANT_TOOL_CALL,
                payload={"tool_call_id": call_id, "tool_name": "read", "arguments_json": "{}"},
            )
        )
        records.append(
            _rec(
                sequence=seq + 1,
                turn_id=turn_id,
                record_type=SessionRecordType.TOOL_RESULT,
                payload={
                    "tool_call_id": call_id,
                    "tool_name": "read",
                    "result": {"out": "x" * result_chars},
                },
            )
        )
        seq += 2
    records.append(
        _rec(
            sequence=seq,
            turn_id=turn_id,
            record_type=SessionRecordType.ASSISTANT_MESSAGE,
            payload={"message_id": f"a-{start}", "content": "done"},
        )
    )
    records.append(_terminal(sequence=seq + 1, turn_id=turn_id))
    return records


def _tool_session(turns: int, result_chars: int = 0) -> list[SessionRecord]:
    records = [_system(0), _summary(1)]
    for i in range(turns):
        records += _tool_turn(10 + 20 * i, f"turn{i}", result_chars)
    return records


def _visible_turns(result: list[SessionRecord]) -> list[str]:
    seen: list[str] = []
    for r in result:
        if r.turn_id.startswith("turn") and r.turn_id not in seen:
            seen.append(r.turn_id)
    return seen


def test_estimate_record_tokens_counts_model_facing_text() -> None:
    user = _rec(payload={"message_id": "m", "content": "я" * 100})
    assert estimate_record_tokens(user) == 50 + 8  # chars / 2 + per-record overhead
    call = _rec(
        record_type=SessionRecordType.ASSISTANT_TOOL_CALL,
        payload={"tool_call_id": "c", "tool_name": "abcd", "arguments_json": '{"q":"xy"}'},
    )
    assert estimate_record_tokens(call) == 7 + 8  # "abcd" + '{"q":"xy"}' = 14 chars
    result = _rec(
        record_type=SessionRecordType.TOOL_RESULT,
        payload={"tool_call_id": "c", "tool_name": "abcd", "result": {"out": "x" * 990}},
    )
    # Sent as compact JSON: {"out":"xxx..."} = 1000 chars.
    assert estimate_record_tokens(result) == 500 + 8
    error = _rec(
        record_type=SessionRecordType.TOOL_RESULT,
        payload={"tool_call_id": "c", "tool_name": "abcd", "result": None, "error": "boom"},
    )
    assert estimate_record_tokens(error) == 2 + 8


def test_tool_heavy_turns_beyond_50_records_replay_within_token_budget() -> None:
    # 10 turns x 10 model-facing records = 100 records, a few thousand tokens.
    records = _tool_session(turns=10)
    result = build_replay(records, budget=5000, token_budget=200_000)
    assert len(result) > 50
    assert _visible_turns(result) == [f"turn{i}" for i in range(10)]
    assert not any(REPLAY_GAP_PAYLOAD_KEY in r.payload for r in result)


def test_token_budget_drops_oldest_turns_by_estimated_tokens() -> None:
    # 4 results x 10k chars: ~20k estimated tokens per turn; 5 turns fit 110k, but over
    # the budget replay drops down to the low watermark (82.5k): 4 turns stay.
    records = _tool_session(turns=8, result_chars=10_000)
    per_turn = sum(estimate_record_tokens(r) for r in _tool_turn(10, "turn0", 10_000))
    assert 20_000 < per_turn < 22_000
    result = build_replay(records, budget=5000, token_budget=110_000)

    assert _visible_turns(result) == ["turn4", "turn5", "turn6", "turn7"]
    gap = next(r for r in result if REPLAY_GAP_PAYLOAD_KEY in r.payload)
    stats = gap.payload[REPLAY_GAP_PAYLOAD_KEY]
    assert stats["dropped_turns"] == 4
    assert stats["dropped_records"] == 40
    assert stats["dropped_tokens"] > 4 * 20_000
    # Order: system, summary, gap marker, visible tail.
    assert result[0].record_type == SessionRecordType.SYSTEM_MESSAGE
    assert result[1].record_type == SessionRecordType.COMPACTION_SUMMARY
    assert result[2] is gap
    kept_tokens = sum(estimate_record_tokens(r) for r in result if r is not gap)
    assert kept_tokens <= 110_000 * REPLAY_TOKEN_LOW_WATERMARK


def _grow_session(turns: int, result_chars: int, token_budget: int) -> list[list[SessionRecord]]:
    """Replay after each turn of a session that grows by one tool-heavy turn at a time."""
    records = [_system(0), _summary(1)]
    replays = []
    for i in range(turns):
        records += _tool_turn(10 + 20 * i, f"turn{i}", result_chars)
        replays.append(build_replay(list(records), budget=5000, token_budget=token_budget))
    return replays


def _has_gap(replay: list[SessionRecord]) -> bool:
    return any(REPLAY_GAP_PAYLOAD_KEY in r.payload for r in replay)


def _replay_tokens(replay: list[SessionRecord]) -> int:
    return sum(estimate_record_tokens(r) for r in replay if REPLAY_GAP_PAYLOAD_KEY not in r.payload)


def test_trimmed_replay_keeps_its_prefix_for_the_next_turns() -> None:
    # ~2.1k estimated tokens per turn, 40k budget: over it, replay drops down to 30k,
    # which leaves room for ~4 more turns before the cut has to move again.
    replays = _grow_session(turns=40, result_chars=1_000, token_budget=40_000)
    first_trim = next(i for i, r in enumerate(replays) if _has_gap(r))
    assert first_trim > 0

    cuts = [_visible_turns(r)[0] for r in replays[first_trim:]]
    for previous, current in zip(replays[first_trim:], replays[first_trim + 1 :], strict=False):
        assert _replay_tokens(current) <= 40_000
        if _visible_turns(current)[0] == _visible_turns(previous)[0]:
            # Same cut: the previous replay (gap marker included) is an exact prefix,
            # so a prompt cache of it is still valid.
            assert current[: len(previous)] == previous
    # Each cut position holds for several turns instead of moving on every turn.
    runs = [cuts.count(cut) for cut in dict.fromkeys(cuts)]
    assert len(runs) >= 3
    assert all(run >= 3 for run in runs[:-1])


def test_trim_after_first_overflow_lands_at_low_watermark_then_holds() -> None:
    replays = _grow_session(turns=30, result_chars=1_000, token_budget=40_000)
    first = next(i for i, r in enumerate(replays) if _has_gap(r))
    # Before the first overflow nothing is dropped; at it, replay drops to <= 30k.
    assert _visible_turns(replays[first - 1])[0] == "turn0"
    assert _replay_tokens(replays[first]) <= 40_000 * REPLAY_TOKEN_LOW_WATERMARK
    # The next three turns keep the same first visible turn and the same gap marker.
    for nxt in replays[first + 1 : first + 4]:
        assert _visible_turns(nxt)[0] == _visible_turns(replays[first])[0]
        assert nxt[: len(replays[first])] == replays[first]


def test_low_watermark_never_drops_the_newest_turn_on_its_own() -> None:
    small = _tool_turn(10, "turn0", 400)  # ~1k tokens
    big = _tool_turn(30, "turn1", 4_000)  # ~8k tokens: above the 7.5k watermark
    records = [_system(0), _summary(1), *small, *big]
    budget = sum(estimate_record_tokens(r) for r in [_system(0), _summary(1), *big]) + 500
    assert sum(estimate_record_tokens(r) for r in big) > budget * REPLAY_TOKEN_LOW_WATERMARK
    result = build_replay(records, budget=5000, token_budget=budget)
    assert _visible_turns(result) == ["turn1"]


def test_token_budget_never_drops_summaries() -> None:
    big_summary = _rec(
        sequence=1,
        turn_id="compaction-1",
        record_type=SessionRecordType.COMPACTION_SUMMARY,
        payload={"message_id": "sum-1", "content": "s" * 40_000, "scope": "session"},
    )
    records = [_system(0), big_summary] + _tool_turn(10, "turn0") + _tool_turn(30, "turn1")
    # The summary alone (~20k tokens) exceeds the budget: it stays, the turns go.
    result = build_replay(records, budget=5000, token_budget=10_000)
    assert result[0].record_type == SessionRecordType.SYSTEM_MESSAGE
    assert result[1] is big_summary
    assert _visible_turns(result) == []
    assert result[2].payload[REPLAY_GAP_PAYLOAD_KEY]["dropped_turns"] == 2


def test_record_budget_still_applies_with_token_budget() -> None:
    records = _tool_session(turns=3)
    # system + summary + 2 turns x 10 records = 22: the oldest turn goes.
    result = build_replay(records, budget=22, token_budget=1_000_000)
    assert _visible_turns(result) == ["turn1", "turn2"]


@pytest.mark.asyncio
async def test_replay_for_turn_applies_token_budget(
    session_store: FilesystemSessionStore,
) -> None:
    await session_store.append_raw(_tool_session(turns=8, result_chars=10_000))
    result = await session_store.replay_for_turn("s1", 5000, token_budget=110_000)
    assert _visible_turns(result) == ["turn4", "turn5", "turn6", "turn7"]


# ---------------------------------------------------------------------------
# Rolling summaries (#138): only the newest rolling summary is replayed
# ---------------------------------------------------------------------------


def _rolling_summary(sequence: int, content: str) -> SessionRecord:
    record = _summary(sequence)
    return record.model_copy(
        update={
            "payload": {**record.payload, "content": content, ROLLING_SUMMARY_PAYLOAD_KEY: True}
        }
    )


def _legacy_summary(sequence: int, content: str) -> SessionRecord:
    record = _summary(sequence)
    return record.model_copy(update={"payload": {**record.payload, "content": content}})


def _summary_contents(records: list[SessionRecord]) -> list[str]:
    return [
        r.payload["content"]
        for r in records
        if r.record_type == SessionRecordType.COMPACTION_SUMMARY
    ]


def test_replay_keeps_all_legacy_summaries() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    records = [_legacy_summary(0, "old 1"), _legacy_summary(1, "old 2"), *_turn(2, "t1", ts)]

    assert _summary_contents(build_replay(records, budget=100)) == ["old 1", "old 2"]


def test_replay_shows_only_latest_rolling_summary() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    records = [
        _legacy_summary(0, "old 1"),
        _legacy_summary(1, "old 2"),
        _rolling_summary(2, "rolling 1"),
        _rolling_summary(3, "rolling 2"),
        *_turn(4, "t1", ts),
    ]

    result = build_replay(records, budget=100)

    assert _summary_contents(result) == ["rolling 2"]
    assert result[0].record_type == SessionRecordType.COMPACTION_SUMMARY
    assert [r.turn_id for r in result[1:]] == ["t1", "t1"]


def test_current_compaction_summaries_order_independent() -> None:
    records = [
        _rolling_summary(2, "rolling"),
        _legacy_summary(0, "old"),
        _legacy_summary(5, "later"),
    ]

    assert _summary_contents(current_compaction_summaries(records)) == ["rolling", "later"]


def test_model_facing_turn_records_marks_interrupted_turn() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    records = [*_turn(0, "t1", ts), _rec(sequence=3, turn_id="t2")]

    result = model_facing_turn_records(records)

    assert result[-1].payload["content"] == INTERRUPTED_TURN_MARKER
    assert [r.record_type for r in result].count(SessionRecordType.TURN_TERMINAL) == 0
