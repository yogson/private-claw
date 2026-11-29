"""
Component ID: CMP_STORE_SESSION_PERSISTENCE

Session replay logic for model-facing history reconstruction.

Implements the replay contract: reconstruct the ordered, validated subset
of session records suitable for injecting into model context.
"""

import json
import math
from datetime import UTC, datetime

from assistant.store.models import (
    REPLAY_GAP_PAYLOAD_KEY,
    SessionRecord,
    SessionRecordType,
    SystemMessageScope,
)

_MODEL_TURN_TYPES = frozenset(
    {
        SessionRecordType.USER_MESSAGE,
        SessionRecordType.ASSISTANT_MESSAGE,
        SessionRecordType.ASSISTANT_TOOL_CALL,
        SessionRecordType.TOOL_RESULT,
        SessionRecordType.SYSTEM_MESSAGE,
    }
)

# Characters per estimated token. Calibrated on stored sessions against the provider's
# ``last_request_input_tokens``: history is mostly Cyrillic text plus tool results sent
# as ``\u``-escaped JSON, ~1.8 chars/token. Plain English is ~4 chars/token, so this
# overestimates it; the default token budget (2x ``token_threshold``) absorbs that.
_CHARS_PER_TOKEN = 2
# Per-record framing (role, content-block and tool_use/tool_result wrappers).
_RECORD_OVERHEAD_TOKENS = 8


def estimate_record_tokens(record: SessionRecord) -> int:
    """Estimate the model-context tokens of one replayed record (chars/2 heuristic).

    Counts the text that ``records_to_messages`` sends to the model: message content,
    tool name + arguments of a tool call, the JSON-encoded result (and error) of a tool
    result. No tokenizer is used; see ``_CHARS_PER_TOKEN``.
    """
    payload = record.payload
    if record.record_type == SessionRecordType.ASSISTANT_TOOL_CALL:
        text = f"{payload.get('tool_name', '')}{payload.get('arguments_json', '')}"
    elif record.record_type == SessionRecordType.TOOL_RESULT:
        result = payload.get("result")
        error = payload.get("error")
        text = json.dumps(result, separators=(",", ":"), default=str) if result is not None else ""
        if error is not None:
            text += str(error)
    else:
        text = str(payload.get("content") or "")
    return math.ceil(len(text) / _CHARS_PER_TOKEN) + _RECORD_OVERHEAD_TOKENS


def build_replay(
    records: list[SessionRecord], budget: int, token_budget: int | None = None
) -> list[SessionRecord]:
    """
    Reconstruct model-facing history from all session records.

    Algorithm:
    - Finds the newest session-scoped system_message and prepends it.
    - Collects COMPACTION_SUMMARY records (oldest→newest) and prepends them
      after the system message so the LLM sees the full chain of summaries.
    - Collects only complete turns (turns with a turn_terminal record).
    - For each complete turn, strips non-model-facing record types and
      removes orphan tool_result records (no matching tool_call).
    - Drops oldest complete turns until the total fits within budget (records)
      and token_budget (estimated tokens, see ``estimate_record_tokens``). When it
      drops any, a synthetic gap-marker user_message (payload key
      ``REPLAY_GAP_PAYLOAD_KEY``) is inserted between the summaries and the
      visible tail, so the omission is never silent. The marker is not counted
      against the budget (it never evicts a turn); a zero budget gets no
      marker. Dropped turns are never covered by a summary: compaction
      removes the records it summarizes from the session.

    Args:
        records: All session records (any order; sorted internally by sequence).
        budget: Maximum number of records to return, plus the gap marker when
                turns are dropped. The session-scoped system_message counts
                against this budget. When exceeded, the oldest complete turns
                are dropped first. With ``token_budget`` set, this is meant as a
                high safety cap, not the normal limiter.
        token_budget: Maximum estimated tokens of the replay (``None``: no token
                limit). The system message and the compaction summaries always
                count against it but are never dropped for it; when exceeded, the
                oldest complete turns are dropped first.

    Returns:
        Ordered list of records ready for model context injection.
        Deterministic for the same input and budget.
    """
    if not records:
        return []

    ordered = sorted(records, key=lambda r: r.sequence)
    latest_system_msg = _find_latest_session_system_message(ordered)
    compaction_summaries = _collect_compaction_summaries(ordered)
    complete_turns = _collect_complete_turns(ordered)
    turn_slots = [_filter_turn_records(tr) for tr in complete_turns]
    turn_slots = [s for s in turn_slots if s]

    result: list[SessionRecord] = []
    remaining_budget = budget

    if latest_system_msg and remaining_budget > 0:
        result.append(latest_system_msg)
        remaining_budget -= 1

    # Prepend compaction summaries (oldest→newest) so the LLM sees context.
    for summary in compaction_summaries:
        if remaining_budget > 0:
            result.append(summary)
            remaining_budget -= 1

    # Summaries and the system message are always kept under the token budget.
    remaining_tokens = None if token_budget is None else token_budget - _estimate_tokens(result)
    slot_tokens = [_estimate_tokens(s) for s in turn_slots]
    turn_records = sum(len(s) for s in turn_slots)
    turn_tokens = sum(slot_tokens)

    dropped: list[list[SessionRecord]] = []
    dropped_tokens = 0
    while turn_slots and (
        turn_records > remaining_budget
        or (remaining_tokens is not None and turn_tokens > remaining_tokens)
    ):
        slot = turn_slots.pop(0)
        tokens = slot_tokens.pop(0)
        dropped.append(slot)
        dropped_tokens += tokens
        turn_records -= len(slot)
        turn_tokens -= tokens
    if dropped and budget > 0:
        result.append(_gap_marker(dropped, dropped_tokens))

    for slot in turn_slots:
        result.extend(slot)
    return result


def _estimate_tokens(records: list[SessionRecord]) -> int:
    return sum(estimate_record_tokens(r) for r in records)


def _gap_marker(dropped: list[list[SessionRecord]], dropped_tokens: int) -> SessionRecord:
    """Build the synthetic user_message that marks omitted (unsummarized) turns."""
    first = dropped[0][0]
    last = dropped[-1][-1]
    dropped_turns = len(dropped)
    dropped_records = sum(len(slot) for slot in dropped)
    content = (
        f"[Context gap: {dropped_turns} earlier turns ({dropped_records} records, "
        f"{_fmt_utc(first.timestamp)} to {_fmt_utc(last.timestamp)}) are omitted from "
        "this context and are not covered by any summary. Decisions and results from "
        "them are not visible here; verify current state before relying on older context.]"
    )
    return SessionRecord(
        session_id=last.session_id,
        # The last dropped record is not in the replay, so its sequence is free and
        # keeps the marker ordered between the summaries and the visible tail.
        sequence=last.sequence,
        event_id=f"replay-gap-{last.sequence}",
        turn_id=f"replay-gap-{last.sequence}",
        timestamp=last.timestamp,
        record_type=SessionRecordType.USER_MESSAGE,
        payload={
            "message_id": f"replay-gap-{last.sequence}",
            "content": content,
            REPLAY_GAP_PAYLOAD_KEY: {
                "dropped_turns": dropped_turns,
                "dropped_records": dropped_records,
                "dropped_tokens": dropped_tokens,
            },
        },
    )


def _fmt_utc(ts: datetime) -> str:
    ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
    return ts.strftime("%Y-%m-%d %H:%M UTC")


def _collect_compaction_summaries(
    ordered: list[SessionRecord],
) -> list[SessionRecord]:
    """Collect all COMPACTION_SUMMARY records in sequence order (oldest→newest)."""
    return [r for r in ordered if r.record_type == SessionRecordType.COMPACTION_SUMMARY]


def _find_latest_session_system_message(
    ordered: list[SessionRecord],
) -> SessionRecord | None:
    latest = None
    for record in ordered:
        if (
            record.record_type == SessionRecordType.SYSTEM_MESSAGE
            and record.payload.get("scope") == SystemMessageScope.SESSION.value
        ):
            latest = record
    return latest


def _collect_complete_turns(ordered: list[SessionRecord]) -> list[list[SessionRecord]]:
    turns: dict[str, list[SessionRecord]] = {}
    turn_order: list[str] = []
    for record in ordered:
        if record.turn_id not in turns:
            turn_order.append(record.turn_id)
            turns[record.turn_id] = []
        turns[record.turn_id].append(record)

    complete: list[list[SessionRecord]] = []
    for turn_id in turn_order:
        turn_records = turns[turn_id]
        if any(r.record_type == SessionRecordType.TURN_TERMINAL for r in turn_records):
            complete.append(turn_records)
    return complete


def _filter_turn_records(turn_records: list[SessionRecord]) -> list[SessionRecord]:
    model_records: list[SessionRecord] = []
    for r in turn_records:
        if r.record_type not in _MODEL_TURN_TYPES:
            continue
        if (
            r.record_type == SessionRecordType.SYSTEM_MESSAGE
            and r.payload.get("scope") == SystemMessageScope.SESSION.value
        ):
            continue
        model_records.append(r)

    # Only include tool call/result pairs where BOTH sides are present.
    # An assistant_tool_call without a result is an open call and must be excluded.
    # A tool_result without a matching call is an orphan and must be excluded.
    call_ids = {
        r.payload.get("tool_call_id")
        for r in model_records
        if r.record_type == SessionRecordType.ASSISTANT_TOOL_CALL
        if r.payload.get("tool_call_id")
    }
    result_ids = {
        r.payload.get("tool_call_id")
        for r in model_records
        if r.record_type == SessionRecordType.TOOL_RESULT
        if r.payload.get("tool_call_id")
    }
    matched_ids = call_ids & result_ids

    return [
        r
        for r in model_records
        if r.record_type
        not in (SessionRecordType.ASSISTANT_TOOL_CALL, SessionRecordType.TOOL_RESULT)
        or r.payload.get("tool_call_id") in matched_ids
    ]
