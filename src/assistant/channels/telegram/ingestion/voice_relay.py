"""
Component ID: CMP_CHANNEL_TELEGRAM_ADAPTER

MtprotoVoiceRelay: turns the owner's voice messages to the bot into text
messages, with Telegram Premium transcription on the owner's own account.

In private chats message ids are per account: the bot's Bot API ``message_id``
of a voice message is not the user account's MTProto ``msg_id``, and
``messages.transcribeAudio`` needs the user-side ``(peer, msg_id)``. So the
relay does not map ids from the bot side. A Telethon user client listens for
the account's own outgoing voice messages in the dialog with the bot,
transcribes each by its own ``msg_id`` and sends the transcript into the same
dialog from the user's account. The bot receives it as an ordinary text
message; the bot-side adapter drops the voice update itself, so only the text
reaches the agent.

On any failure the relay sends a short error notice through the bot (callback
passed to start()) and nothing reaches the agent. The relay connects in the
background: a failed connection is logged and never blocks or crashes startup;
while it is not ready, the bot-side adapter answers voice messages with an
error notice instead. A network failure of the initial connect is retried with a
fixed delay, and Telethon itself reconnects without limit after a drop. A
missing, revoked or disallowed session is not retried: it stays failed until the
session string is replaced and the app restarted.
"""

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

import structlog
from telethon import events
from telethon.errors import AuthKeyError, FloodWaitError, RPCError, UnauthorizedError
from telethon.tl.types import UpdateTranscribedAudio

from assistant.channels.telegram.ingestion.interfaces import (
    TranscriptionFailure,
    VoiceRelayInterface,
)
from assistant.channels.telegram.ingestion.mtproto_worker import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    TelethonTranscriptionWorker,
)
from assistant.channels.telegram.ingestion.transcription import (
    DEFAULT_TRANSCRIPTION_TIMEOUT_SECONDS,
    VoiceTranscriptionService,
)
from assistant.observability.correlation import generate_trace_id, reset_trace_id, set_trace_id

logger = structlog.get_logger(__name__)

VoiceNoticeSender = Callable[[int, str, str], Awaitable[None]]
"""Sends an error notice through the bot: (chat_id, text, trace_id)."""

# Leaves room under Telegram's 4096-unit message limit (UTF-16, emoji count twice).
TRANSCRIPT_CHUNK_CHARS = 4000
_SEEN_MSG_IDS_LIMIT = 256
_DEFAULT_CONNECT_TIMEOUT_SECONDS = 30.0
_DEFAULT_CONNECT_RETRY_DELAY_SECONDS = 30.0

_FAILURE_MESSAGES: dict[TranscriptionFailure, str] = {
    TranscriptionFailure.PREMIUM_REQUIRED: (
        "Telegram Premium is required, or the free transcription quota is used up."
    ),
    TranscriptionFailure.QUOTA_EXCEEDED: "Telegram transcription limit reached, try again later.",
    TranscriptionFailure.SESSION_INVALID: (
        "The Telegram user session is missing or expired (run make telegram-login)."
    ),
    TranscriptionFailure.UNAVAILABLE: "The Telegram user session is not connected.",
    TranscriptionFailure.TIMEOUT: "Telegram did not finish the transcription in time.",
    TranscriptionFailure.EMPTY: "The transcript is empty.",
    TranscriptionFailure.SEND_FAILED: "Could not send the transcript to this chat.",
    TranscriptionFailure.NOT_RELAYED: (
        "This voice message wasn't transcribed: only voice messages you send in this private "
        "chat while voice transcription is active are transcribed. Please resend it."
    ),
    TranscriptionFailure.ERROR: "Telegram returned an error.",
}


def voice_failure_message(reason: TranscriptionFailure) -> str:
    """User-facing notice for a voice message that was not transcribed."""
    detail = _FAILURE_MESSAGES.get(reason, _FAILURE_MESSAGES[TranscriptionFailure.ERROR])
    return f"⚠️ Voice message not transcribed. {detail} Please send it as text."


def split_transcript(text: str, limit: int = TRANSCRIPT_CHUNK_CHARS) -> list[str]:
    """Split a transcript into message-sized chunks, preferring whitespace boundaries."""
    chunks: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        cut = rest.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


class MtprotoVoiceRelay(VoiceRelayInterface):
    """
    Telethon user-client relay: transcribes the owner's outgoing voice
    messages to the bot and resends them as text from the owner's account.

    ``client_factory`` builds the (unconnected) Telethon client; it runs in the
    background connect task, so an invalid session string is a start failure.
    """

    def __init__(
        self,
        client_factory: Callable[[], Any],
        *,
        bot_user_id: int,
        allowed_user_ids: list[int],
        timeout_seconds: float = DEFAULT_TRANSCRIPTION_TIMEOUT_SECONDS,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        connect_timeout_seconds: float = _DEFAULT_CONNECT_TIMEOUT_SECONDS,
        connect_retry_delay_seconds: float = _DEFAULT_CONNECT_RETRY_DELAY_SECONDS,
    ) -> None:
        self._client_factory = client_factory
        self._bot_user_id = bot_user_id
        self._allowed_user_ids = frozenset(allowed_user_ids)
        self._timeout_seconds = timeout_seconds
        self._poll_interval = poll_interval_seconds
        self._connect_timeout = connect_timeout_seconds
        self._connect_retry_delay = connect_retry_delay_seconds
        self._client: Any = None
        self._worker: TelethonTranscriptionWorker | None = None
        self._service: VoiceTranscriptionService | None = None
        self._notice_sender: VoiceNoticeSender | None = None
        self._owner_id: int | None = None
        self._authorized = False
        self._ready_since: datetime | None = None
        self._failure: TranscriptionFailure | None = None
        self._connect_task: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._seen_msg_ids: OrderedDict[int, None] = OrderedDict()

    @property
    def is_ready(self) -> bool:
        return (
            self._authorized
            and self._owner_id is not None
            and self._client is not None
            and bool(self._client.is_connected())
        )

    @property
    def owner_id(self) -> int | None:
        return self._owner_id

    @property
    def ready_since(self) -> datetime | None:
        return self._ready_since

    @property
    def not_ready_reason(self) -> TranscriptionFailure | None:
        if self.is_ready:
            return None
        return self._failure or TranscriptionFailure.UNAVAILABLE

    async def start(self, notice_sender: VoiceNoticeSender) -> None:
        """Connect the user client in the background; returns at once."""
        self._notice_sender = notice_sender
        if self._connect_task is None:
            self._connect_task = asyncio.create_task(self._connect())

    async def wait_started(self) -> None:
        """Wait for the background connect attempt to finish (tests, diagnostics)."""
        if self._connect_task is not None:
            await asyncio.shield(self._connect_task)

    async def stop(self) -> None:
        """Cancel in-flight work and disconnect the user client."""
        if self._connect_task is not None and not self._connect_task.done():
            self._connect_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._connect_task
        pending = list(self._tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._authorized = False
        if self._client is not None:
            try:
                await self._client.disconnect()
            except Exception as exc:
                logger.warning("telegram.voice_relay.disconnect_failed", error=str(exc))
        logger.info("telegram.voice_relay.stopped")

    async def _connect(self) -> None:
        """Connect in the background; retry transient failures after the returned delay."""
        while (delay := await self._connect_once()) is not None:
            await asyncio.sleep(delay)

    async def _connect_once(self) -> float | None:
        """One connect attempt. The delay in seconds before a retry, or None to stop."""
        try:
            self._client = self._client_factory()
            await asyncio.wait_for(self._client.connect(), timeout=self._connect_timeout)
            # Not is_user_authorized(): it turns every RPC error into "not authorized".
            # get_me() returns None on a 401 and raises on anything else.
            me = await self._client.get_me()
            if me is None:
                await self._fail_start(
                    TranscriptionFailure.SESSION_INVALID,
                    hint="session string is missing, expired or revoked; run make telegram-login",
                )
                return None
        except (OSError, TimeoutError) as exc:
            await self._fail_start(
                TranscriptionFailure.UNAVAILABLE,
                error=f"{type(exc).__name__}: {exc}",
                retry_in_seconds=self._connect_retry_delay,
            )
            return self._connect_retry_delay
        except Exception as exc:
            if isinstance(exc, ValueError | UnauthorizedError | AuthKeyError):
                # A malformed or revoked session, a duplicated auth key: retrying won't fix it.
                await self._fail_start(
                    TranscriptionFailure.SESSION_INVALID, error=f"{type(exc).__name__}: {exc}"
                )
                return None
            if isinstance(exc, RPCError):
                # FloodWait, server or timeout error: transient, retry (after the flood wait).
                delay = self._connect_retry_delay
                if isinstance(exc, FloodWaitError):
                    delay = max(delay, float(exc.seconds))
                await self._fail_start(
                    TranscriptionFailure.UNAVAILABLE,
                    error=f"{type(exc).__name__}: {exc}",
                    retry_in_seconds=delay,
                )
                return delay
            await self._fail_start(
                TranscriptionFailure.UNAVAILABLE, error=f"{type(exc).__name__}: {exc}"
            )
            return None

        owner_id = int(me.id)
        if getattr(me, "bot", False) or owner_id not in self._allowed_user_ids:
            await self._fail_start(
                TranscriptionFailure.SESSION_INVALID,
                account_id=owner_id,
                hint="the session must belong to a user in the Telegram allowlist",
            )
            return None

        self._worker = TelethonTranscriptionWorker(
            self._client, poll_interval_seconds=self._poll_interval
        )
        self._service = VoiceTranscriptionService(
            self._worker, timeout_seconds=self._timeout_seconds
        )
        self._client.add_event_handler(self._on_new_message, events.NewMessage(outgoing=True))
        self._client.add_event_handler(self._on_raw_update, events.Raw(UpdateTranscribedAudio))
        self._owner_id = owner_id
        self._failure = None
        self._ready_since = datetime.now(UTC)
        self._authorized = True
        logger.info(
            "telegram.voice_relay.started",
            account_id=owner_id,
            bot_user_id=self._bot_user_id,
            premium=getattr(me, "premium", None),
        )
        return None

    async def _fail_start(self, reason: TranscriptionFailure, **log_fields: Any) -> None:
        """Remember why the relay is not ready and drop the half-started client."""
        self._failure = reason
        logger.error("telegram.voice_relay.start_failed", reason=reason.value, **log_fields)
        client, self._client = self._client, None
        if client is not None:
            with suppress(Exception):
                await client.disconnect()

    async def _on_raw_update(self, update: Any) -> None:
        if self._worker is not None and isinstance(update, UpdateTranscribedAudio):
            self._worker.on_transcribed_audio(update)

    async def _on_new_message(self, event: Any) -> None:
        """Pick the owner's own voice messages in the dialog with the bot; ignore the rest."""
        message = event.message
        if (
            not event.out
            or not event.is_private
            or event.chat_id != self._bot_user_id
            or getattr(message, "voice", None) is None
        ):
            # Text (including the transcripts this relay sends), other chats, other media.
            return
        msg_id = int(message.id)
        if msg_id in self._seen_msg_ids:
            return
        self._seen_msg_ids[msg_id] = None
        while len(self._seen_msg_ids) > _SEEN_MSG_IDS_LIMIT:
            self._seen_msg_ids.popitem(last=False)
        # Handled in an own task: a pending transcription waits for a later update,
        # and stop() can cancel in-flight work.
        task = asyncio.create_task(self._handle_voice(event, msg_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle_voice(self, event: Any, msg_id: int) -> None:
        trace_id = generate_trace_id()
        token = set_trace_id(trace_id)
        try:
            logger.info(
                "telegram.voice_relay.voice_received",
                msg_id=msg_id,
                duration_seconds=_voice_duration(event.message),
                trace_id=trace_id,
            )
            if self._service is None:
                await self._report(TranscriptionFailure.UNAVAILABLE, msg_id, trace_id)
                return
            try:
                peer = await event.get_input_chat()
            except Exception as exc:
                logger.warning(
                    "telegram.voice_relay.peer_resolve_failed",
                    msg_id=msg_id,
                    error=f"{type(exc).__name__}: {exc}",
                    trace_id=trace_id,
                )
                await self._report(TranscriptionFailure.ERROR, msg_id, trace_id)
                return
            transcript, reason = await self._service.transcribe(peer, msg_id, trace_id)
            if reason is not None or transcript is None:
                if reason == TranscriptionFailure.SESSION_INVALID:
                    self._authorized = False
                    self._failure = reason
                await self._report(reason or TranscriptionFailure.EMPTY, msg_id, trace_id)
                return
            try:
                for chunk in split_transcript(transcript):
                    await self._client.send_message(
                        peer, chunk, parse_mode=None, link_preview=False
                    )
            except Exception as exc:
                logger.warning(
                    "telegram.voice_relay.send_failed",
                    msg_id=msg_id,
                    error=f"{type(exc).__name__}: {exc}",
                    trace_id=trace_id,
                )
                await self._report(TranscriptionFailure.SEND_FAILED, msg_id, trace_id)
                return
            logger.info(
                "telegram.voice_relay.transcript_sent",
                msg_id=msg_id,
                transcript_chars=len(transcript),
                trace_id=trace_id,
            )
        finally:
            reset_trace_id(token)

    async def _report(self, reason: TranscriptionFailure, msg_id: int, trace_id: str) -> None:
        logger.warning(
            "telegram.voice_relay.voice_failed",
            msg_id=msg_id,
            reason=reason.value,
            trace_id=trace_id,
        )
        if self._notice_sender is None or self._owner_id is None:
            return
        try:
            await self._notice_sender(self._owner_id, voice_failure_message(reason), trace_id)
        except Exception as exc:
            logger.warning(
                "telegram.voice_relay.notice_failed",
                msg_id=msg_id,
                error=f"{type(exc).__name__}: {exc}",
                trace_id=trace_id,
            )


def _voice_duration(message: Any) -> int | None:
    file = getattr(message, "file", None)
    duration = getattr(file, "duration", None)
    return int(duration) if isinstance(duration, int | float) else None
