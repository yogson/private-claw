"""
Component ID: CMP_CHANNEL_TELEGRAM_ADAPTER

Contracts for Telegram voice transcription through the MTProto user client:
the transcription worker, its typed failure reasons, and the readiness view of
the voice relay that the bot-side adapter consults.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from enum import StrEnum


class TranscriptionFailure(StrEnum):
    """Why a voice message could not be turned into transcript text."""

    TIMEOUT = "timeout"
    EMPTY = "empty_result"
    PREMIUM_REQUIRED = "premium_required"
    QUOTA_EXCEEDED = "quota_exceeded"
    SESSION_INVALID = "session_invalid"
    UNAVAILABLE = "unavailable"
    SEND_FAILED = "send_failed"
    NOT_RELAYED = "not_relayed"
    ERROR = "error"


class TranscriptionError(Exception):
    """Raised by a worker for a failure with a known reason."""

    def __init__(self, reason: TranscriptionFailure, detail: str = "") -> None:
        super().__init__(detail or reason.value)
        self.reason = reason
        self.detail = detail


class TranscriptionWorkerInterface(ABC):
    """Abstract interface for the Telegram MTProto transcription worker."""

    @abstractmethod
    async def transcribe(self, peer: object, msg_id: int) -> str | None:
        """
        Request Telegram's built-in transcription for a voice message.

        ``peer`` and ``msg_id`` identify the message in the user account's own
        message box (MTProto ids are per account in private chats, so a Bot API
        ``message_id`` cannot be used). Waits for a pending transcription to
        become final. Returns the transcript text, or None if it is empty.
        Raises TranscriptionError for known failures (no Premium, quota, invalid
        session, ...); other exceptions are unexpected errors.
        """


class VoiceRelayInterface(ABC):
    """Readiness view of the MTProto voice relay, consulted by the bot-side adapter."""

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        """True when the user client is connected, authorized and listening."""

    @property
    @abstractmethod
    def owner_id(self) -> int | None:
        """User id of the session account (the only sender the relay handles), once known."""

    @property
    @abstractmethod
    def ready_since(self) -> datetime | None:
        """When the relay first became ready; it never sees voice sent before that."""

    @property
    @abstractmethod
    def not_ready_reason(self) -> TranscriptionFailure | None:
        """Why the relay is not ready (None while it is ready)."""
