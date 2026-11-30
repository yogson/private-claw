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
    REPLAY_INTERRUPTED_PAYLOAD_KEY,
    ROLLING_SUMMARY_PAYLOAD_KEY,
    SessionRecord,
    SessionRecordType,
    SystemMessageScope,
    TurnTerminalStatus,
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
# When the token budget forces dropping turns, drop down to this fraction of the budget
# (low watermark) instead of just below it. The replay then has room to grow for several
# turns with the same first visible turn, so its prefix (and the provider's prompt cache
# of it) stays stable instead of shifting by one turn on every turn.
REPLAY_TOKEN_LOW_WATERMARK = 0.75

# Reply shown after the user message of a turn that never recorded one: the turn has no
# turn_terminal yet (crashed, killed by a restart, or still running) or startup recovery
# closed it as interrupted. One text for both, so recovery does not change the replay.
INTERRUPTED_TURN_MARKER = (
    "[Turn interrupted: no reply to the message above was recorded (the turn crashed or "
    "was stopped by a restart). Tool calls made in it are not shown and may or may not "
    "have taken effect. Do not repeat side-effectful actions from it (merges, restarts, "
    "deployments, sending messages, delegating tasks, writes) without first verifying "
    "the current state, e.g. the PR, issue or task status; if unsure, ask the user.]"
)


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
    - Prepends the current compaction summaries after the system message (see
      ``current_compaction_summaries``): the newest rolling summary, which
      supersedes all earlier ones, or the full chain (oldest→newest) of a legacy
      session that has no rolling summary yet.
    - Collects complete turns (turns with a turn_terminal record) and unfinished
      turns that have a user_message (persisted at turn start; no terminal because the
      turn crashed, was killed by a restart, or is still running).
    - For each turn, strips non-model-facing record types and
      removes orphan tool_result records (no matching tool_call).
    - A turn without an assistant_message that is unfinished, or that startup
      recovery closed as ``interrupted``, gets a synthetic assistant_message
      (``INTERRUPTED_TURN_MARKER``, payload key ``REPLAY_INTERRUPTED_PAYLOAD_KEY``)
      after its records, so its user message stays visible and is marked unanswered.
    - Drops oldest complete turns until the total fits within budget (records)
      and token_budget (estimated tokens, see ``estimate_record_tokens``). Over the
      token budget it drops down to ``REPLAY_TOKEN_LOW_WATERMARK`` of it, and the
      cut is replayed turn by turn (see ``_replay_cut``) so it stays put until the
      visible turns outgrow the budget again. When it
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
                oldest complete turns are dropped first, down to the low watermark.

    Returns:
        Ordered list of records ready for model context injection.
        Deterministic for the same input and budget.
    """
    if not records:
        return []

    ordered = sorted(records, key=lambda r: r.sequence)
    latest_system_msg = _find_latest_session_system_message(ordered)
    compaction_summaries = current_compaction_summaries(ordered)
    turn_slots = [_turn_slot(tr) for tr in _collect_turns(ordered)]
    turn_slots = [s for s in turn_slots if s]

    result: list[SessionRecord] = []
    remaining_budget = budget

    if latest_system_msg and remaining_budget > 0:
        result.append(latest_system_msg)
        remaining_budget -= 1

    # Prepend the current compaction summaries (oldest→newest) so the LLM sees context.
    for summary in compaction_summaries:
        if remaining_budget > 0:
            result.append(summary)
            remaining_budget -= 1

    # Summaries and the system message are always kept under the token budget.
    remaining_tokens = None if token_budget is None else token_budget - _estimate_tokens(result)
    slot_tokens = [_estimate_tokens(s) for s in turn_slots]
    cut = _replay_cut([len(s) for s in turn_slots], slot_tokens, remaining_budget, remaining_tokens)
    dropped = turn_slots[:cut]
    if dropped and budget > 0:
        result.append(_gap_marker(dropped, sum(slot_tokens[:cut])))

    for slot in turn_slots[cut:]:
        result.extend(slot)
    return result


def _replay_cut(
    slot_records: list[int], slot_tokens: list[int], max_records: int, max_tokens: int | None
) -> int:
    """Number of oldest turns to drop so the rest fits ``max_records`` and ``max_tokens``.

    Replays the turns oldest to newest as if replay had run after each of them: a turn
    that pushes the visible turns over ``max_tokens`` drops the oldest ones down to
    ``REPLAY_TOKEN_LOW_WATERMARK * max_tokens`` (never the newest turn for the watermark
    alone), and the cut stays where it is while the visible turns still fit. So a new
    turn moves the cut only when the budget is exceeded again, not on every turn. The
    cut depends only on the records, so it needs no stored state; compaction (which
    removes the summarized turns) starts it over.

    ``max_records`` is a hard cap with no watermark: over it, the fewest turns needed
    are dropped. A turn bigger than the budget on its own is dropped too.
    """
    cut = 0
    records = 0
    tokens = 0
    for newest in range(len(slot_tokens)):
        records += slot_records[newest]
        tokens += slot_tokens[newest]
        if max_tokens is not None and tokens > max_tokens:
            low_watermark = math.floor(max_tokens * REPLAY_TOKEN_LOW_WATERMARK)
            while cut < newest and tokens > low_watermark:
                records -= slot_records[cut]
                tokens -= slot_tokens[cut]
                cut += 1
        while cut <= newest and (
            records > max_records or (max_tokens is not None and tokens > max_tokens)
        ):
            records -= slot_records[cut]
            tokens -= slot_tokens[cut]
            cut += 1
    return cut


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


def is_rolling_summary(record: SessionRecord) -> bool:
    """Whether a compaction summary supersedes all summaries written before it."""
    return (
        record.record_type == SessionRecordType.COMPACTION_SUMMARY
        and record.payload.get(ROLLING_SUMMARY_PAYLOAD_KEY) is True
    )


def current_compaction_summaries(records: list[SessionRecord]) -> list[SessionRecord]:
    """The compaction summaries that describe the session's compacted history now.

    A rolling summary merges the previous summaries into one, so only the newest
    rolling summary (and any summary after it, which a rolling compaction never
    writes) is current; older summaries stay in the session file for history and
    the compaction count. A legacy session (no rolling summary yet) keeps all its
    summaries, oldest→newest, as replay always showed them.
    """
    summaries = [
        r
        for r in sorted(records, key=lambda r: r.sequence)
        if r.record_type == SessionRecordType.COMPACTION_SUMMARY
    ]
    for index in range(len(summaries) - 1, -1, -1):
        if is_rolling_summary(summaries[index]):
            return summaries[index:]
    return summaries


def model_facing_turn_records(records: list[SessionRecord]) -> list[SessionRecord]:
    """Turn records as replay shows them to the model, without any budget.

    Same per-turn processing as ``build_replay``: non-model-facing records and
    unpaired tool calls/results are dropped, and an interrupted turn gets the
    synthetic ``INTERRUPTED_TURN_MARKER`` reply. Used for the compaction summarizer
    input, so it does not describe an interrupted request as answered.
    """
    ordered = sorted(records, key=lambda r: r.sequence)
    return [r for turn in _collect_turns(ordered) for r in _turn_slot(turn)]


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


def _collect_turns(ordered: list[SessionRecord]) -> list[list[SessionRecord]]:
    """Complete turns and unfinished turns with a user message, in order of first record."""
    turns: dict[str, list[SessionRecord]] = {}
    turn_order: list[str] = []
    for record in ordered:
        if record.turn_id not in turns:
            turn_order.append(record.turn_id)
            turns[record.turn_id] = []
        turns[record.turn_id].append(record)

    collected: list[list[SessionRecord]] = []
    for turn_id in turn_order:
        turn_records = turns[turn_id]
        if any(
            r.record_type in (SessionRecordType.TURN_TERMINAL, SessionRecordType.USER_MESSAGE)
            for r in turn_records
        ):
            collected.append(turn_records)
    return collected


def _turn_slot(turn_records: list[SessionRecord]) -> list[SessionRecord]:
    """Model-facing records of one turn, plus the interrupted marker if it applies."""
    slot = _filter_turn_records(turn_records)
    if _is_interrupted(turn_records, slot):
        slot.append(_interrupted_marker(slot[-1]))
    return slot


def _is_interrupted(turn_records: list[SessionRecord], slot: list[SessionRecord]) -> bool:
    """Whether the turn's user message has no recorded reply because the turn never ended.

    True when the slot has a user message but no assistant message, and the turn has no
    terminal or a startup-recovery ``interrupted`` one. Turns that end without a reply on
    purpose (confirmation resolutions: ``completed``) are not interrupted.
    """
    statuses = [
        r.payload.get("status")
        for r in turn_records
        if r.record_type == SessionRecordType.TURN_TERMINAL
    ]
    if statuses and TurnTerminalStatus.INTERRUPTED.value not in statuses:
        return False
    return any(r.record_type == SessionRecordType.USER_MESSAGE for r in slot) and not any(
        r.record_type == SessionRecordType.ASSISTANT_MESSAGE for r in slot
    )


def _interrupted_marker(last: SessionRecord) -> SessionRecord:
    """Build the synthetic assistant_message that closes an interrupted turn."""
    return SessionRecord(
        session_id=last.session_id,
        # Same sequence as the turn's last replayed record: it sorts right after it.
        sequence=last.sequence,
        event_id=f"replay-interrupted-{last.turn_id}",
        turn_id=last.turn_id,
        timestamp=last.timestamp,
        record_type=SessionRecordType.ASSISTANT_MESSAGE,
        payload={
            "message_id": f"replay-interrupted-{last.turn_id}",
            "content": INTERRUPTED_TURN_MARKER,
            REPLAY_INTERRUPTED_PAYLOAD_KEY: True,
        },
    )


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
