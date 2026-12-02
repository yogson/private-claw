"""
Component ID: CMP_CHANNEL_TELEGRAM_ADAPTER

TelethonTranscriptionWorker: Telegram's built-in voice transcription
(``messages.transcribeAudio``) through the user's own MTProto session.

A pending result is final once Telegram sends ``updateTranscribedAudio`` with
``pending`` unset (delivered here by the relay through on_transcribed_audio()).
The request is also repeated every ``poll_interval_seconds`` as a fallback, for
an update that arrived before its waiter was registered or was never sent.
The caller bounds the whole wait with its own timeout.
"""

import asyncio
from typing import Any

import structlog
from telethon import errors
from telethon.tl.functions.messages import TranscribeAudioRequest

from assistant.channels.telegram.ingestion.interfaces import (
    TranscriptionError,
    TranscriptionFailure,
    TranscriptionWorkerInterface,
)

logger = structlog.get_logger(__name__)

DEFAULT_POLL_INTERVAL_SECONDS = 5.0


def map_rpc_error(exc: Exception) -> TranscriptionFailure:
    """Map a Telethon exception to a transcription failure reason."""
    if isinstance(exc, errors.UnauthorizedError):
        # AUTH_KEY_UNREGISTERED, SESSION_REVOKED, USER_DEACTIVATED, ...
        return TranscriptionFailure.SESSION_INVALID
    if isinstance(exc, errors.FloodError):
        return TranscriptionFailure.QUOTA_EXCEEDED
    if isinstance(exc, errors.PremiumAccountRequiredError):
        # Also raised when a non-Premium account has used up its free trial.
        return TranscriptionFailure.PREMIUM_REQUIRED
    if isinstance(exc, errors.RPCError):
        # Errors without a dedicated Telethon class keep the server message.
        message = (exc.message or "").upper()
        if "PREMIUM" in message:
            return TranscriptionFailure.PREMIUM_REQUIRED
        if "FLOOD" in message or "LIMIT" in message:
            return TranscriptionFailure.QUOTA_EXCEEDED
        return TranscriptionFailure.ERROR
    if isinstance(exc, ConnectionError | OSError):
        return TranscriptionFailure.UNAVAILABLE
    return TranscriptionFailure.ERROR


class TelethonTranscriptionWorker(TranscriptionWorkerInterface):
    """Calls ``messages.transcribeAudio`` with a Telethon user client."""

    def __init__(
        self,
        client: Any,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    ) -> None:
        self._client = client
        self._poll_interval = poll_interval_seconds
        self._waiters: dict[int, asyncio.Future[str]] = {}

    async def transcribe(self, peer: object, msg_id: int) -> str | None:
        result = await self._request(peer, msg_id)
        while getattr(result, "pending", False):
            transcription_id = int(result.transcription_id)
            logger.debug(
                "telegram.transcription.pending",
                msg_id=msg_id,
                transcription_id=transcription_id,
            )
            future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            self._waiters[transcription_id] = future
            try:
                text = await asyncio.wait_for(future, timeout=self._poll_interval)
            except TimeoutError:
                result = await self._request(peer, msg_id)
                continue
            finally:
                if self._waiters.get(transcription_id) is future:
                    del self._waiters[transcription_id]
            return text or None
        final_text = getattr(result, "text", None)
        return str(final_text) if final_text else None

    def on_transcribed_audio(self, update: Any) -> None:
        """Resolve the waiter of a final ``updateTranscribedAudio``; partial updates are ignored."""
        if getattr(update, "pending", False):
            return
        future = self._waiters.get(int(update.transcription_id))
        if future is not None and not future.done():
            future.set_result(str(update.text or ""))

    async def _request(self, peer: object, msg_id: int) -> Any:
        try:
            return await self._client(TranscribeAudioRequest(peer=peer, msg_id=msg_id))
        except errors.RPCError as exc:
            raise TranscriptionError(map_rpc_error(exc), str(exc)) from exc
        except (ConnectionError, OSError) as exc:
            raise TranscriptionError(TranscriptionFailure.UNAVAILABLE, str(exc)) from exc
