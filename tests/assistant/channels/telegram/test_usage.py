"""
Unit tests for Telegram usage statistics service.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from genai_prices import Usage, calc_price
from structlog.testing import capture_logs

from assistant.channels.telegram.models import EventType, NormalizedEvent
from assistant.channels.telegram.usage import (
    UsageStatsService,
    _parse_session_chat_id,
    _record_date,
    _session_belongs_to_user,
    _turn_user_id_map,
)
from assistant.core.events.models import EventSource
from assistant.store.filesystem.session import FilesystemSessionStore
from assistant.store.models import SessionRecord, SessionRecordType


def test_parse_session_chat_id_extracts_chat_id() -> None:
    assert _parse_session_chat_id("tg:123") == 123
    assert _parse_session_chat_id("tg:123:abc") == 123
    assert _parse_session_chat_id("tg:99999") == 99999


def test_parse_session_chat_id_returns_none_for_invalid() -> None:
    assert _parse_session_chat_id("other:123") is None
    assert _parse_session_chat_id("tg:") is None
    assert _parse_session_chat_id("tg:abc") is None


def test_session_belongs_to_user_chat_derived() -> None:
    """Session tg:123 belongs to user 123 (private chat)."""
    records: list[SessionRecord] = []
    assert _session_belongs_to_user("tg:123", "123", records) is True
    assert _session_belongs_to_user("tg:123:abc", "123", records) is True


def test_session_belongs_to_user_user_message_payload() -> None:
    """Session belongs to user when user_message has matching user_id."""
    records = [
        SessionRecord(
            session_id="tg:456",
            sequence=0,
            event_id="ev-1",
            turn_id="turn-1",
            timestamp=datetime.now(UTC),
            record_type=SessionRecordType.USER_MESSAGE,
            payload={"user_id": "999", "message_id": "m1", "content": "hi"},
        ),
    ]
    assert _session_belongs_to_user("tg:456", "999", records) is True
    assert _session_belongs_to_user("tg:456", "123", records) is False


def test_record_date_extracts_date() -> None:
    ts = datetime(2025, 3, 13, 14, 30, 0, tzinfo=UTC)
    record = SessionRecord(
        session_id="tg:123",
        sequence=0,
        event_id="ev-1",
        turn_id="turn-1",
        timestamp=ts,
        record_type=SessionRecordType.ASSISTANT_MESSAGE,
        payload={"message_id": "m1", "content": "hi"},
    )
    assert _record_date(record) == ts.date()


@pytest.mark.asyncio
async def test_build_usage_response_empty_store_returns_no_usage_message(
    tmp_path: Path,
) -> None:
    """When no usage is recorded, returns 'No usage recorded yet' message."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    service = UsageStatsService(session_store=store)
    event = NormalizedEvent(
        event_id="ev-1",
        event_type=EventType.USER_TEXT_MESSAGE,
        source=EventSource.TELEGRAM,
        session_id="tg:123",
        user_id="123",
        created_at=datetime.now(UTC),
        trace_id="trace-1",
        text="/usage",
        metadata={"chat_id": 123},
    )
    response = await service.build_usage_response(event)
    assert response is not None
    assert "No usage recorded yet" in response.text


def test_turn_user_id_map_builds_from_user_messages() -> None:
    """_turn_user_id_map extracts turn_id -> user_id from user_message records."""
    records = [
        SessionRecord(
            session_id="tg:123",
            sequence=0,
            event_id="ev-1",
            turn_id="turn-a",
            timestamp=datetime.now(UTC),
            record_type=SessionRecordType.USER_MESSAGE,
            payload={"user_id": "999", "message_id": "m1", "content": "hi"},
        ),
        SessionRecord(
            session_id="tg:123",
            sequence=1,
            event_id="ev-2",
            turn_id="turn-b",
            timestamp=datetime.now(UTC),
            record_type=SessionRecordType.USER_MESSAGE,
            payload={"user_id": "111", "message_id": "m2", "content": "bye"},
        ),
    ]
    assert _turn_user_id_map(records) == {"turn-a": "999", "turn-b": "111"}


@pytest.mark.asyncio
async def test_archive_session_usage_persists_after_reset(tmp_path: Path) -> None:
    """Archived usage appears in Today/Month after session is cleared."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    archive_dir = tmp_path / "usage_archive"
    service = UsageStatsService(
        session_store=store,
        archive_dir=archive_dir,
    )
    await store.append(
        [
            SessionRecord(
                session_id="tg:123",
                sequence=0,
                event_id="ev-1",
                turn_id="turn-1",
                timestamp=datetime.now(UTC),
                record_type=SessionRecordType.USER_MESSAGE,
                payload={"user_id": "123", "message_id": "m1", "content": "hi"},
            ),
            SessionRecord(
                session_id="tg:123",
                sequence=1,
                event_id="msg-1",
                turn_id="turn-1",
                timestamp=datetime.now(UTC),
                record_type=SessionRecordType.ASSISTANT_MESSAGE,
                payload={
                    "message_id": "msg-1",
                    "content": "reply",
                    "usage": {"input_tokens": 50, "output_tokens": 20},
                    "user_id": "123",
                },
            ),
        ]
    )
    await service.archive_session_usage("tg:123", "123")
    await store.clear_session("tg:123")

    event = NormalizedEvent(
        event_id="ev-usage",
        event_type=EventType.USER_TEXT_MESSAGE,
        source=EventSource.TELEGRAM,
        session_id="tg:123",
        user_id="123",
        created_at=datetime.now(UTC),
        trace_id="trace-1",
        text="/usage",
        metadata={"chat_id": 123},
    )
    response = await service.build_usage_response(event)
    assert response is not None
    assert "No usage recorded" not in response.text
    assert "50 in / 20 out" in response.text


@pytest.mark.asyncio
async def test_build_usage_response_excludes_other_users_usage(tmp_path: Path) -> None:
    """Usage from assistant records attributed to another user is not counted."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(
        [
            SessionRecord(
                session_id="tg:123",
                sequence=0,
                event_id="turn-1",
                turn_id="turn-1",
                timestamp=datetime.now(UTC),
                record_type=SessionRecordType.USER_MESSAGE,
                payload={"user_id": "999", "message_id": "m1", "content": "hi"},
            ),
            SessionRecord(
                session_id="tg:123",
                sequence=1,
                event_id="msg-1",
                turn_id="turn-1",
                timestamp=datetime.now(UTC),
                record_type=SessionRecordType.ASSISTANT_MESSAGE,
                payload={
                    "message_id": "msg-1",
                    "content": "reply",
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                    "user_id": "999",
                },
            ),
        ]
    )
    service = UsageStatsService(session_store=store)
    event = NormalizedEvent(
        event_id="ev-usage",
        event_type=EventType.USER_TEXT_MESSAGE,
        source=EventSource.TELEGRAM,
        session_id="tg:123",
        user_id="123",
        created_at=datetime.now(UTC),
        trace_id="trace-1",
        text="/usage",
        metadata={"chat_id": 123},
    )
    response = await service.build_usage_response(event)
    assert response is not None
    assert "0 in / 0 out" in response.text or "No usage recorded" in response.text


# ---------------------------------------------------------------------------
# Cache-aware pricing (#123)
# ---------------------------------------------------------------------------

_MODEL = "claude-sonnet-5-5"
# input_tokens is the run total and includes cache reads/writes (pydantic-ai convention).
_CACHED_USAGE = {
    "input_tokens": 200_000,
    "output_tokens": 2_000,
    "cache_read_tokens": 150_000,
    "cache_write_tokens": 20_000,
    "cache_write_1h_tokens": 0,
}


def _usage_event(user_id: str = "123") -> NormalizedEvent:
    return NormalizedEvent(
        event_id="ev-usage",
        event_type=EventType.USER_TEXT_MESSAGE,
        source=EventSource.TELEGRAM,
        session_id=f"tg:{user_id}",
        user_id=user_id,
        created_at=datetime.now(UTC),
        trace_id="trace-1",
        text="/usage",
        metadata={"chat_id": int(user_id)},
    )


def _turn(
    turn_id: str, sequence: int, usage: dict, user_id: str = "123", session_id: str = "tg:123"
) -> list[SessionRecord]:
    return [
        SessionRecord(
            session_id=session_id,
            sequence=sequence,
            event_id=f"ev-{turn_id}",
            turn_id=turn_id,
            timestamp=datetime.now(UTC),
            record_type=SessionRecordType.USER_MESSAGE,
            payload={"user_id": user_id, "message_id": f"m-{turn_id}", "content": "hi"},
        ),
        SessionRecord(
            session_id=session_id,
            sequence=sequence + 1,
            event_id=f"msg-{turn_id}",
            turn_id=turn_id,
            timestamp=datetime.now(UTC),
            record_type=SessionRecordType.ASSISTANT_MESSAGE,
            payload={
                "message_id": f"msg-{turn_id}",
                "content": "reply",
                "model_id": _MODEL,
                "usage": usage,
                "user_id": user_id,
            },
        ),
    ]


def _genai_cost(**tokens: int) -> float:
    return float(calc_price(Usage(**tokens), _MODEL, provider_id="anthropic").total_price)


@pytest.mark.asyncio
async def test_cached_turn_cost_uses_cache_rates(tmp_path: Path) -> None:
    """Cache reads/writes are priced at genai-prices cache rates, not as base input."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, _CACHED_USAGE))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    expected = _genai_cost(**_CACHED_USAGE)
    uncached = _genai_cost(input_tokens=200_000, output_tokens=2_000)
    assert round(expected, 4) != round(uncached, 4)
    assert text.count(f"Cost: ${expected:.4f}") == 3  # session, today, month
    assert "200000 in / 2000 out" in text


@pytest.mark.asyncio
async def test_legacy_usage_without_cache_fields_is_priced_as_uncached(tmp_path: Path) -> None:
    """Records written before the cache split keep today's (all-uncached) pricing."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, {"input_tokens": 200_000, "output_tokens": 2_000}))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    expected = _genai_cost(input_tokens=200_000, output_tokens=2_000)
    assert text.count(f"Cost: ${expected:.4f}") == 3


@pytest.mark.asyncio
async def test_archived_rows_keep_cache_aware_cost(tmp_path: Path) -> None:
    """The cost frozen into the archive (/reset) uses cache rates and stores the split."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    archive_dir = tmp_path / "usage_archive"
    await store.append(_turn("t1", 0, _CACHED_USAGE))
    service = UsageStatsService(session_store=store, archive_dir=archive_dir)

    await service.archive_session_usage("tg:123", "123")
    await store.clear_session("tg:123")
    text = (await service.build_usage_response(_usage_event())).text

    expected = _genai_cost(**_CACHED_USAGE)
    assert text.count(f"Cost: ${expected:.4f}") == 2  # today, month (session is empty)
    row = json.loads((archive_dir / "123.jsonl").read_text())
    assert row["cache_read_tokens"] == 150_000
    assert row["cache_write_tokens"] == 20_000
    assert row["cache_write_1h_tokens"] == 0


@pytest.mark.asyncio
async def test_archived_rows_keep_cache_write_1h_tokens(tmp_path: Path) -> None:
    """Archive rows keep the 1-hour cache-write share so 5m and 1h writes stay apart."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    archive_dir = tmp_path / "usage_archive"
    await store.append(_turn("t1", 0, {**_CACHED_USAGE, "cache_write_1h_tokens": 8_000}))
    service = UsageStatsService(session_store=store, archive_dir=archive_dir)

    await service.archive_session_usage("tg:123", "123")

    row = json.loads((archive_dir / "123.jsonl").read_text())
    assert row["cache_write_tokens"] == 20_000
    assert row["cache_write_1h_tokens"] == 8_000
    assert row["cost_usd"] == _genai_cost(**{**_CACHED_USAGE, "cache_write_1h_tokens": 8_000})


# ---------------------------------------------------------------------------
# Unpriced turns (unknown model / inconsistent cache data) (#123)
# ---------------------------------------------------------------------------

_INCOMPLETE_NOTE = "_Cost is incomplete: 2 turn(s) could not be priced"


def _unpriced_turns() -> list[SessionRecord]:
    """A priced turn, an unknown-model turn and a turn with cache_read > input."""
    unknown = _turn("t2", 2, {"input_tokens": 1_000, "output_tokens": 10})
    unknown[1].payload["model_id"] = "no-such-model"
    return (
        _turn("t1", 0, _CACHED_USAGE)
        + unknown
        + _turn("t3", 4, {"input_tokens": 10, "output_tokens": 1, "cache_read_tokens": 20})
    )


@pytest.mark.asyncio
async def test_unpriced_turns_are_flagged_and_logged(tmp_path: Path) -> None:
    """Unpriceable turns count as $0 but /usage says the cost is incomplete and a
    warning names the model and the reason, instead of silently showing $0 as exact."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_unpriced_turns())
    service = UsageStatsService(session_store=store)

    with capture_logs() as logs:
        text = (await service.build_usage_response(_usage_event())).text

    assert text.count(f"Cost: ${_genai_cost(**_CACHED_USAGE):.4f}") == 3
    assert _INCOMPLETE_NOTE in text
    warnings = {
        (e["model_id"], e["reason"].split(":")[0])
        for e in logs
        if e["event"] == "usage.cost_unknown" and e["path"] == "usage"
    }
    assert warnings == {("no-such-model", "LookupError"), (_MODEL, "ValueError")}


@pytest.mark.asyncio
async def test_unpriced_turns_stay_flagged_after_archiving(tmp_path: Path) -> None:
    """An archived unpriceable turn keeps a null cost, so /usage still flags it."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    archive_dir = tmp_path / "usage_archive"
    await store.append(_unpriced_turns())
    service = UsageStatsService(session_store=store, archive_dir=archive_dir)

    with capture_logs() as logs:
        await service.archive_session_usage("tg:123", "123")
    await store.clear_session("tg:123")
    text = (await service.build_usage_response(_usage_event())).text

    costs = [json.loads(line)["cost_usd"] for line in (archive_dir / "123.jsonl").open()]
    assert costs[1:] == [None, None]
    assert {e["model_id"] for e in logs if e["event"] == "usage.cost_unknown"} == {
        "no-such-model",
        _MODEL,
    }
    assert text.count(f"Cost: ${_genai_cost(**_CACHED_USAGE):.4f}") == 2  # today, month
    assert _INCOMPLETE_NOTE in text


@pytest.mark.asyncio
async def test_priced_usage_has_no_incomplete_note(tmp_path: Path) -> None:
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, _CACHED_USAGE))
    service = UsageStatsService(session_store=store)

    with capture_logs() as logs:
        text = (await service.build_usage_response(_usage_event())).text

    assert "incomplete" not in text
    assert not [e for e in logs if e["event"] == "usage.cost_unknown"]


@pytest.mark.asyncio
async def test_archive_compacted_usage_archives_only_removed_turns_for_every_user(
    tmp_path: Path,
) -> None:
    """Only the summarized turns are archived (kept turns stay live), for each owner."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    archive_dir = tmp_path / "usage_archive"
    usage = {"input_tokens": 100, "output_tokens": 10}
    records = _turn("t1", 0, usage) + _turn("t2", 2, usage, user_id="999") + _turn("t3", 4, usage)
    service = UsageStatsService(session_store=store, archive_dir=archive_dir)

    await service.archive_compacted_usage("tg:123", records, {"t1", "t2"})

    rows_123 = (archive_dir / "123.jsonl").read_text().strip().splitlines()
    rows_999 = (archive_dir / "999.jsonl").read_text().strip().splitlines()
    assert len(rows_123) == 1  # t1 only; kept t3 is not archived
    assert len(rows_999) == 1  # t2 belongs to another user of the session


def _compaction_summary(sequence: int, timestamp: datetime) -> SessionRecord:
    return SessionRecord(
        session_id="tg:123",
        sequence=sequence,
        event_id=f"compaction-{sequence}",
        turn_id=f"compaction-{sequence}",
        timestamp=timestamp,
        record_type=SessionRecordType.COMPACTION_SUMMARY,
        payload={"message_id": f"summary-{sequence}", "content": "summary"},
    )


def _service(store: FilesystemSessionStore) -> UsageStatsService:
    return UsageStatsService(
        session_store=store, compaction_token_threshold=400_000, max_compactions=10
    )


@pytest.mark.asyncio
async def test_context_line_shows_last_request_size_threshold_and_percent(tmp_path: Path) -> None:
    """Context is the last turn's last_request_input_tokens, not the summed run total."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(
        _turn(
            "t1",
            0,
            {"input_tokens": 500_000, "output_tokens": 100, "last_request_input_tokens": 300_000},
        )
    )
    await store.append(
        _turn(
            "t2",
            2,
            {"input_tokens": 190_000, "output_tokens": 100, "last_request_input_tokens": 87_412},
        )
    )

    text = (await _service(store).build_usage_response(_usage_event())).text

    assert "  Context: 87,412 / 400,000 (22%)" in text
    assert "  Compactions: 0/10" in text
    # Existing totals are untouched (no thousands separators).
    assert "690000 in / 200 out" in text
    # The new lines belong to the "Current session" block.
    assert text.index("Context:") < text.index("*Today")


@pytest.mark.asyncio
async def test_context_line_unknown_without_last_request_tokens(tmp_path: Path) -> None:
    """Records written before last_request_input_tokens existed show unknown."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, {"input_tokens": 200_000, "output_tokens": 2_000}))

    text = (await _service(store).build_usage_response(_usage_event())).text

    assert "  Context: unknown" in text
    assert "Compactions: 0/10" in text


@pytest.mark.asyncio
async def test_context_line_without_compaction_config_shows_size_only(tmp_path: Path) -> None:
    """With compaction unconfigured there is no threshold, percent or compactions line."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(
        _turn(
            "t1",
            0,
            {"input_tokens": 9_000, "output_tokens": 10, "last_request_input_tokens": 4_321},
        )
    )

    text = (await UsageStatsService(session_store=store).build_usage_response(_usage_event())).text

    assert "  Context: 4,321\n" in text
    assert "Compactions" not in text


@pytest.mark.asyncio
async def test_compactions_line_counts_summaries_and_resets_stale_context(tmp_path: Path) -> None:
    """Compactions used/max counts summary records; a compaction after the last turn
    makes the stored (pre-compaction) context size unknown until the next turn."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    usage = {"input_tokens": 5_000, "output_tokens": 10, "last_request_input_tokens": 390_000}
    await store.append(_turn("t1", 0, usage))
    await store.append([_compaction_summary(2, datetime.now(UTC))])
    service = _service(store)

    text = (await service.build_usage_response(_usage_event())).text

    assert "  Compactions: 1/10" in text
    assert "  Context: unknown" in text

    await store.append(
        _turn(
            "t2",
            3,
            {"input_tokens": 60_000, "output_tokens": 10, "last_request_input_tokens": 60_000},
        )
    )
    text = (await service.build_usage_response(_usage_event())).text

    assert "  Context: 60,000 / 400,000 (15%)" in text
    assert "  Compactions: 1/10" in text


# ---------------------------------------------------------------------------
# Input token breakdown: new / cache read / cache write (#123)
# ---------------------------------------------------------------------------


def _input_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("  Input:")]


@pytest.mark.asyncio
async def test_input_line_splits_input_into_new_read_and_write_in_every_block(
    tmp_path: Path,
) -> None:
    """``Tokens`` stays as is; ``Input`` adds new + read + write == in, per block."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, _CACHED_USAGE))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    # in=200_000: 30_000 new + 150_000 read + 20_000 write, 150k / 200k = 75%
    expected = "  Input: 30,000 new · 150,000 cache read · 20,000 cache write (75% from cache)"
    assert _input_lines(text) == [expected] * 3  # session, today, month
    assert text.count("  Tokens: 200000 in / 2000 out") == 3
    assert text.count("Cost: $") == 3


@pytest.mark.asyncio
async def test_input_line_shows_1h_writes_only_when_non_zero_and_includes_them_in_write(
    tmp_path: Path,
) -> None:
    """1h writes are a part of ``cache_write_tokens``, not an addition to it."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, {**_CACHED_USAGE, "cache_write_1h_tokens": 8_000}))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    expected = (
        "  Input: 30,000 new · 150,000 cache read · 20,000 cache write (8,000 1h) (75% from cache)"
    )
    assert _input_lines(text) == [expected] * 3


@pytest.mark.asyncio
async def test_input_line_sums_turns_and_uses_thousands_separators(tmp_path: Path) -> None:
    store = FilesystemSessionStore(tmp_path / "sessions")
    first = {
        "input_tokens": 1_000_000,
        "output_tokens": 10,
        "cache_read_tokens": 600_000,
        "cache_write_tokens": 100_000,
    }
    second = {
        "input_tokens": 234_567,
        "output_tokens": 20,
        "cache_read_tokens": 34_567,
        "cache_write_tokens": 50_000,
        "cache_write_1h_tokens": 5_000,
    }
    await store.append(_turn("t1", 0, first))
    await store.append(_turn("t2", 2, second))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    # in = 1,234,567 = 500,000 new + 634,567 read + 150,000 write
    expected = (
        "  Input: 450,000 new · 634,567 cache read · 150,000 cache write (5,000 1h) "
        "(51% from cache)"
    )
    assert _input_lines(text) == [expected] * 3
    assert "  Tokens: 1234567 in / 30 out" in text


@pytest.mark.asyncio
async def test_input_line_old_records_without_cache_fields_count_as_new(tmp_path: Path) -> None:
    """Records without cache fields don't crash: all their input counts as new."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, {"input_tokens": 5_000, "output_tokens": 50}))
    await store.append(_turn("t2", 2, _CACHED_USAGE))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    # in = 205,000 = 35,000 new (5,000 old + 30,000) + 150,000 read + 20,000 write
    assert "  Tokens: 205000 in / 2050 out" in text
    assert (
        _input_lines(text)
        == ["  Input: 35,000 new · 150,000 cache read · 20,000 cache write (73% from cache)"] * 3
    )


@pytest.mark.asyncio
async def test_input_line_only_old_records_has_zero_cache_and_zero_percent(
    tmp_path: Path,
) -> None:
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, {"input_tokens": 5_000, "output_tokens": 50}))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    assert (
        _input_lines(text)
        == ["  Input: 5,000 new · 0 cache read · 0 cache write (0% from cache)"] * 3
    )


@pytest.mark.asyncio
async def test_input_line_zero_input_omits_percentage(tmp_path: Path) -> None:
    """Output-only usage: input is 0, so no percentage (and no division by zero)."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    await store.append(_turn("t1", 0, {"input_tokens": 0, "output_tokens": 70}))
    service = UsageStatsService(session_store=store)

    text = (await service.build_usage_response(_usage_event())).text

    assert _input_lines(text) == ["  Input: 0 new · 0 cache read · 0 cache write"] * 3
    assert "from cache" not in text


@pytest.mark.asyncio
async def test_input_line_includes_archived_rows_in_today_and_month_only(
    tmp_path: Path,
) -> None:
    """After /reset the archived split feeds Today/Month; the empty session shows zeros."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    archive_dir = tmp_path / "usage_archive"
    await store.append(_turn("t1", 0, {**_CACHED_USAGE, "cache_write_1h_tokens": 8_000}))
    service = UsageStatsService(session_store=store, archive_dir=archive_dir)
    await service.archive_session_usage("tg:123", "123")
    await store.clear_session("tg:123")
    # Live turn on top of the archived one (new session after /reset).
    await store.append(_turn("t2", 0, _CACHED_USAGE))

    text = (await service.build_usage_response(_usage_event())).text

    session, today, month = _input_lines(text)
    assert (
        session == "  Input: 30,000 new · 150,000 cache read · 20,000 cache write (75% from cache)"
    )
    both = (
        "  Input: 60,000 new · 300,000 cache read · 40,000 cache write (8,000 1h) (75% from cache)"
    )
    assert today == month == both


@pytest.mark.asyncio
async def test_input_line_legacy_archive_rows_without_cache_fields(tmp_path: Path) -> None:
    """Archive rows written before the cache split count as all-new input."""
    store = FilesystemSessionStore(tmp_path / "sessions")
    archive_dir = tmp_path / "usage_archive"
    archive_dir.mkdir()
    today = datetime.now(UTC).date().isoformat()
    row = {"date": today, "input_tokens": 7_000, "output_tokens": 70, "cost_usd": 0.01}
    (archive_dir / "123.jsonl").write_text(json.dumps(row) + "\n")
    service = UsageStatsService(session_store=store, archive_dir=archive_dir)

    text = (await service.build_usage_response(_usage_event())).text

    session, today_line, month = _input_lines(text)
    assert session == "  Input: 0 new · 0 cache read · 0 cache write"
    legacy = "  Input: 7,000 new · 0 cache read · 0 cache write (0% from cache)"
    assert today_line == month == legacy
