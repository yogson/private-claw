"""
Component ID: CMP_CORE_SESSION_CONTEXT

Session metadata models for unified session lifecycle management.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class SessionStatus(StrEnum):
    """Lifecycle status of a session."""

    ACTIVE = "active"
    SUSPENDED = "suspended"
    ARCHIVED = "archived"


class SessionType(StrEnum):
    """Type of session."""

    REGULAR = "regular"
    LONG_RUNNING = "long_running"


@dataclass(frozen=True)
class SessionMetadata:
    """Immutable session metadata set at creation."""

    session_id: str
    context_id: str  # e.g., "telegram:123456"
    created_at: datetime
    session_type: SessionType = SessionType.REGULAR

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to dictionary for persistence."""
        return {
            "session_id": self.session_id,
            "context_id": self.context_id,
            "created_at": self.created_at.isoformat(),
            "session_type": self.session_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionMetadata":
        """Deserialize metadata from dictionary."""
        created_at = data["created_at"]
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        return cls(
            session_id=data["session_id"],
            context_id=data["context_id"],
            created_at=created_at,
            session_type=SessionType(data.get("session_type", "regular")),
        )


@dataclass(frozen=True)
class CompactionBackoffState:
    """Automatic compaction is paused after summarizer failures until ``retry_after``.

    Owned by the orchestrator (``compaction_backoff``); persisted with the session state
    so the backoff survives a restart.
    """

    failures: int
    retry_after: datetime
    last_failure_at: datetime
    last_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "failures": self.failures,
            "retry_after": self.retry_after.isoformat(),
            "last_failure_at": self.last_failure_at.isoformat(),
            "last_reason": self.last_reason,
        }

    @classmethod
    def from_dict(cls, data: object) -> "CompactionBackoffState | None":
        """Parse a persisted state; None when absent or malformed (no backoff)."""
        if not isinstance(data, dict):
            return None
        try:
            failures = int(data["failures"])
            retry_after = _aware_utc(datetime.fromisoformat(str(data["retry_after"])))
            last_failure_at = _aware_utc(datetime.fromisoformat(str(data["last_failure_at"])))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if failures < 1:
            return None
        return cls(
            failures=failures,
            retry_after=retry_after,
            last_failure_at=last_failure_at,
            last_reason=str(data.get("last_reason", "")),
        )


def _aware_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts


@dataclass
class SessionState:
    """Mutable session state that changes during lifecycle."""

    status: SessionStatus = SessionStatus.ACTIVE
    last_activity_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    turn_count: int = 0
    compaction_backoff: CompactionBackoffState | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to dictionary for persistence."""
        data: dict[str, Any] = {
            "status": self.status.value,
            "last_activity_at": self.last_activity_at.isoformat(),
            "turn_count": self.turn_count,
        }
        if self.compaction_backoff is not None:
            data["compaction_backoff"] = self.compaction_backoff.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        """Deserialize state from dictionary."""
        last_activity = data.get("last_activity_at")
        if isinstance(last_activity, str):
            last_activity = datetime.fromisoformat(last_activity)
        elif last_activity is None:
            last_activity = datetime.now(UTC)
        return cls(
            status=SessionStatus(data.get("status", "active")),
            last_activity_at=last_activity,
            turn_count=data.get("turn_count", 0),
            compaction_backoff=CompactionBackoffState.from_dict(data.get("compaction_backoff")),
        )
