"""
Component ID: CMP_CORE_CHAT_COMPACTION

Per-session backoff for automatic compaction after a summarizer failure.

A failing summarizer (outage, bad key, timeout, empty output) would otherwise be called
again on every turn that needs compaction. Forced compaction (replay drops unsummarized
turns) makes that almost every turn of a long session, and with a large token threshold
each attempt is slow and expensive. After a failure, automatic compaction waits a wall-time
delay that doubles with each consecutive failure, up to a cap. A successful compaction
clears the backoff. Manual ``/compact`` ignores the backoff, but its failures still count.

Wall time, not a turn count, bounds the cost: an outage costs at most one summarizer call
per session per delay, however often the user writes.

The orchestrator keeps the state in memory (authoritative within the process) and mirrors
it into ``SessionState.compaction_backoff``, which is persisted with the session metadata
at the end of each turn, so a restart does not reset it.
"""

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from assistant.core.session.metadata import CompactionBackoffState

# First retry delay after a summarizer failure; doubles per consecutive failure.
COMPACTION_BACKOFF_BASE_SECONDS: int = 5 * 60
# Upper bound for the retry delay.
COMPACTION_BACKOFF_MAX_SECONDS: int = 2 * 60 * 60
# Failure reasons longer than this are truncated (they are logged and persisted).
_MAX_REASON_CHARS = 300


def _utcnow() -> datetime:
    return datetime.now(UTC)


def backoff_delay_seconds(failures: int) -> int:
    """Retry delay after ``failures`` consecutive failures (>= 1): base * 2^(n-1), capped."""
    exponent = max(failures - 1, 0)
    # Cap the exponent first so a long failure streak cannot build a huge integer.
    if exponent >= 32:
        return COMPACTION_BACKOFF_MAX_SECONDS
    return min(COMPACTION_BACKOFF_BASE_SECONDS << exponent, COMPACTION_BACKOFF_MAX_SECONDS)


class CompactionBackoffTracker:
    """In-memory per-session compaction backoff, mirrored into the session state.

    A session id maps to its state, or to ``None`` when it is known to have no backoff
    (so a stale persisted state is not loaded again over a newer in-memory reset).
    """

    def __init__(self, clock: Callable[[], datetime] = _utcnow) -> None:
        self._clock = clock
        self._states: dict[str, CompactionBackoffState | None] = {}

    def now(self) -> datetime:
        return self._clock()

    def hydrate(self, session_id: str, persisted: object) -> None:
        """Load the persisted state of a session this process has not seen yet."""
        if session_id in self._states:
            return
        if not isinstance(persisted, CompactionBackoffState):
            self._states[session_id] = None
            return
        # A corrupted value or a clock jump must not park compaction for longer than the cap.
        latest = self._clock() + timedelta(seconds=COMPACTION_BACKOFF_MAX_SECONDS)
        if persisted.retry_after > latest:
            persisted = replace(persisted, retry_after=latest)
        self._states[session_id] = persisted

    def get(self, session_id: str) -> CompactionBackoffState | None:
        return self._states.get(session_id)

    def blocking(self, session_id: str) -> CompactionBackoffState | None:
        """The session's backoff state if automatic compaction must wait now, else None."""
        state = self._states.get(session_id)
        if state is None or self._clock() >= state.retry_after:
            return None
        return state

    def record_failure(self, session_id: str, reason: str) -> CompactionBackoffState:
        """Count a summarizer failure and schedule the next automatic attempt."""
        previous = self._states.get(session_id)
        failures = (previous.failures if previous is not None else 0) + 1
        now = self._clock()
        state = CompactionBackoffState(
            failures=failures,
            retry_after=now + timedelta(seconds=backoff_delay_seconds(failures)),
            last_failure_at=now,
            last_reason=reason[:_MAX_REASON_CHARS],
        )
        self._states[session_id] = state
        return state

    def reset(self, session_id: str) -> bool:
        """Clear the backoff after a successful compaction. True if one was active."""
        had_state = self._states.get(session_id) is not None
        self._states[session_id] = None
        return had_state
