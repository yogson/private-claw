"""
Component ID: CMP_CORE_CHAT_COMPACTION

Reusable token usage calculation from persisted session records.

Extracted from telegram usage aggregation for cross-component reuse.
"""

from assistant.store.interfaces import SessionStoreInterface
from assistant.store.models import SessionRecord, SessionRecordType


async def calculate_session_total_tokens(
    session_store: SessionStoreInterface,
    session_id: str,
    records: list[SessionRecord] | None = None,
) -> int:
    """Return the current context size from the most recent assistant_message record.

    Uses ``usage.last_request_input_tokens`` of the last ``ASSISTANT_MESSAGE`` record
    (highest ``sequence``) that carries a ``usage`` field: the input size (cache
    included) of the final model request of that turn, i.e. the real context.
    ``usage.input_tokens`` is NOT used: it sums all requests of a multi-request
    (tool-using) run and overstates the context, causing false compactions.

    Fallback: records written before ``last_request_input_tokens`` existed, or whose
    provider reported no per-request usage, carry only the run total. Their context
    size is unknown and ``0`` is returned, so compaction is not triggered on an
    inflated number; the next completed turn persists the real value.

    Args:
        session_store: Session persistence interface.
        session_id: The session to calculate tokens for.
        records: Optional pre-loaded session records to avoid a redundant read.

    Returns:
        ``last_request_input_tokens`` from the most recent assistant message with
        usage data, or ``0`` if there is no such record or it lacks the value.
    """
    if records is None:
        records = await session_store.read_session(session_id)

    last = latest_usage_record(records)
    if last is None:
        return 0
    context_tokens = (last.payload.get("usage") or {}).get("last_request_input_tokens")
    return int(context_tokens) if isinstance(context_tokens, int) else 0


def latest_usage_record(records: list[SessionRecord]) -> SessionRecord | None:
    """Return the ``ASSISTANT_MESSAGE`` record with the highest ``sequence`` that has usage.

    Only main-agent turns are persisted as assistant messages (delegation feedback
    turns included: they run the same agent); summarizer and recap calls are not
    stored in the session, so they never become the latest record.
    """
    latest: SessionRecord | None = None
    for r in records:
        if r.record_type != SessionRecordType.ASSISTANT_MESSAGE:
            continue
        if isinstance(r.payload.get("usage"), dict) and (
            latest is None or r.sequence > latest.sequence
        ):
            latest = r
    return latest
