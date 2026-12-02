"""
Unit tests for MtprotoVoiceRelay (mocked Telethon client), build_voice_relay and
the voice transcription config switch.
"""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from telethon import errors
from telethon.tl.types import PeerUser, UpdateTranscribedAudio
from telethon.tl.types.messages import TranscribedAudio

from assistant.channels.telegram.ingestion.factory import (
    bot_user_id_from_token,
    build_voice_relay,
)
from assistant.channels.telegram.ingestion.interfaces import TranscriptionFailure
from assistant.channels.telegram.ingestion.voice_relay import (
    MtprotoVoiceRelay,
    split_transcript,
    voice_failure_message,
)
from assistant.core.config.loader import ConfigLoader
from assistant.core.config.schemas import TelegramChannelConfig

OWNER_ID = 123456
BOT_ID = 777000111
PEER = "input-peer-bot"


class FakeTelethonClient:
    """Stands in for telethon.TelegramClient: records handlers, requests and sends."""

    def __init__(
        self,
        *results: object,
        authorized: bool = True,
        me_id: int = OWNER_ID,
        connect_exc: Exception | None = None,
        me_exc: Exception | None = None,
        send_exc: Exception | None = None,
    ) -> None:
        self._results = list(results)
        self._authorized = authorized
        self._me_id = me_id
        self._connect_exc = connect_exc
        self._me_exc = me_exc
        self._send_exc = send_exc
        self.connected = False
        self.connect_calls = 0
        self.handlers: list[tuple[Any, Any]] = []
        self.requests: list[Any] = []
        self.sent: list[tuple[Any, str, dict[str, Any]]] = []

    async def connect(self) -> None:
        self.connect_calls += 1
        if self._connect_exc is not None:
            raise self._connect_exc
        self.connected = True

    def is_connected(self) -> bool:
        return self.connected

    async def get_me(self) -> Any:
        if self._me_exc is not None:
            raise self._me_exc
        if not self._authorized:
            return None  # like Telethon on a 401
        return SimpleNamespace(id=self._me_id, bot=False, premium=True)

    def add_event_handler(self, callback: Any, event: Any) -> None:
        self.handlers.append((callback, event))

    async def __call__(self, request: Any) -> Any:
        self.requests.append(request)
        result = self._results.pop(0) if len(self._results) > 1 else self._results[0]
        if isinstance(result, BaseException):
            raise result
        return result

    async def send_message(self, peer: Any, text: str, **kwargs: Any) -> None:
        if self._send_exc is not None:
            raise self._send_exc
        self.sent.append((peer, text, kwargs))

    async def disconnect(self) -> None:
        self.connected = False


def _voice_event(
    msg_id: int = 77,
    *,
    out: bool = True,
    chat_id: int = BOT_ID,
    voice: bool = True,
    is_private: bool = True,
) -> Any:
    message = SimpleNamespace(
        id=msg_id,
        voice=object() if voice else None,
        file=SimpleNamespace(duration=4),
    )
    return SimpleNamespace(
        out=out,
        is_private=is_private,
        chat_id=chat_id,
        message=message,
        get_input_chat=AsyncMock(return_value=PEER),
    )


class Harness:
    def __init__(self, client: FakeTelethonClient, *, timeout: float = 1.0) -> None:
        self.client = client
        self.notices: list[tuple[int, str, str]] = []
        self.relay = MtprotoVoiceRelay(
            lambda: client,
            bot_user_id=BOT_ID,
            allowed_user_ids=[OWNER_ID],
            timeout_seconds=timeout,
            poll_interval_seconds=0.01,
            connect_retry_delay_seconds=0.01,
        )

    async def notice_sender(self, chat_id: int, text: str, trace_id: str) -> None:
        self.notices.append((chat_id, text, trace_id))

    async def start(self) -> None:
        await self.relay.start(self.notice_sender)
        await self.relay.wait_started()

    def handler(self, event_type: str) -> Any:
        for callback, builder in self.client.handlers:
            if type(builder).__name__ == event_type:
                return callback
        raise AssertionError(f"no {event_type} handler registered")

    async def send_voice(self, event: Any) -> None:
        await self.handler("NewMessage")(event)
        await self.drain()

    async def drain(self) -> None:
        tasks = list(self.relay._tasks)
        if tasks:
            await asyncio.gather(*tasks)


def _final(text: str) -> TranscribedAudio:
    return TranscribedAudio(transcription_id=5, text=text, pending=None)


def _pending() -> TranscribedAudio:
    return TranscribedAudio(transcription_id=5, text="", pending=True)


# --- Success paths ---


@pytest.mark.asyncio
async def test_voice_transcribed_and_resent_as_text_from_user_account() -> None:
    h = Harness(FakeTelethonClient(_final("buy milk")))
    await h.start()
    assert h.relay.is_ready

    await h.send_voice(_voice_event(msg_id=77))

    # transcribeAudio is called with the user-side peer and msg_id, not a bot-side id.
    assert h.client.requests[0].peer == PEER
    assert h.client.requests[0].msg_id == 77
    assert h.client.sent == [(PEER, "buy milk", {"parse_mode": None, "link_preview": False})]
    assert h.notices == []


@pytest.mark.asyncio
async def test_pending_transcription_waits_for_update() -> None:
    h = Harness(FakeTelethonClient(_pending()))
    h.relay._poll_interval = 10.0
    await h.start()

    await h.handler("NewMessage")(_voice_event())
    for _ in range(100):
        if h.relay._worker is not None and h.relay._worker._waiters:
            break
        await asyncio.sleep(0.001)
    await h.handler("Raw")(
        UpdateTranscribedAudio(peer=PeerUser(BOT_ID), msg_id=77, transcription_id=5, text="later")
    )
    await h.drain()

    assert [text for _, text, _ in h.client.sent] == ["later"]
    assert h.notices == []


@pytest.mark.asyncio
async def test_pending_transcription_polled_until_final() -> None:
    h = Harness(FakeTelethonClient(_pending(), _final("polled text")))
    await h.start()
    await h.send_voice(_voice_event())
    assert [text for _, text, _ in h.client.sent] == ["polled text"]
    assert len(h.client.requests) == 2


@pytest.mark.asyncio
async def test_long_transcript_sent_in_chunks() -> None:
    long_text = " ".join(["word"] * 2000)  # ~10k chars
    h = Harness(FakeTelethonClient(_final(long_text)))
    await h.start()
    await h.send_voice(_voice_event())
    chunks = [text for _, text, _ in h.client.sent]
    assert len(chunks) == 3
    assert all(len(chunk) <= 4000 for chunk in chunks)
    assert " ".join(chunks) == long_text


# --- Filtering ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        _voice_event(voice=False),  # text, e.g. the transcript the relay sent itself
        _voice_event(out=False),  # incoming (e.g. a voice from the bot)
        _voice_event(chat_id=424242),  # the owner's voice to someone else
        _voice_event(is_private=False),
    ],
)
async def test_other_messages_are_ignored(event: Any) -> None:
    h = Harness(FakeTelethonClient(_final("x")))
    await h.start()
    await h.send_voice(event)
    assert h.client.requests == []
    assert h.client.sent == []
    assert h.notices == []


@pytest.mark.asyncio
async def test_same_voice_message_handled_once() -> None:
    h = Harness(FakeTelethonClient(_final("once")))
    await h.start()
    await h.send_voice(_voice_event(msg_id=5))
    await h.send_voice(_voice_event(msg_id=5))
    assert len(h.client.sent) == 1


# --- Failures: chat error notice, nothing sent on to the agent ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (errors.PremiumAccountRequiredError(None), TranscriptionFailure.PREMIUM_REQUIRED),
        (errors.FloodWaitError(None, capture=60), TranscriptionFailure.QUOTA_EXCEEDED),
        (errors.AuthKeyUnregisteredError(None), TranscriptionFailure.SESSION_INVALID),
        (_final(""), TranscriptionFailure.EMPTY),
        (RuntimeError("boom"), TranscriptionFailure.ERROR),
    ],
)
async def test_transcription_failure_sends_notice_and_no_text(
    result: object, reason: TranscriptionFailure
) -> None:
    h = Harness(FakeTelethonClient(result))
    await h.start()
    await h.send_voice(_voice_event())
    assert h.client.sent == []
    assert [(chat_id, text) for chat_id, text, _ in h.notices] == [
        (OWNER_ID, voice_failure_message(reason))
    ]


@pytest.mark.asyncio
async def test_timeout_sends_notice_and_no_text() -> None:
    h = Harness(FakeTelethonClient(_pending()), timeout=0.05)
    await h.start()
    await h.send_voice(_voice_event())
    assert h.client.sent == []
    assert [text for _, text, _ in h.notices] == [
        voice_failure_message(TranscriptionFailure.TIMEOUT)
    ]


@pytest.mark.asyncio
async def test_send_failure_sends_notice() -> None:
    h = Harness(FakeTelethonClient(_final("text"), send_exc=errors.RPCError(None, "CHAT_WRITE")))
    await h.start()
    await h.send_voice(_voice_event())
    assert [text for _, text, _ in h.notices] == [
        voice_failure_message(TranscriptionFailure.SEND_FAILED)
    ]


@pytest.mark.asyncio
async def test_revoked_session_makes_relay_not_ready() -> None:
    h = Harness(FakeTelethonClient(errors.AuthKeyUnregisteredError(None)))
    await h.start()
    await h.send_voice(_voice_event())
    assert not h.relay.is_ready  # the bot side now answers voice messages itself


@pytest.mark.asyncio
async def test_notice_failure_is_swallowed() -> None:
    h = Harness(FakeTelethonClient(_final("")))
    await h.relay.start(AsyncMock(side_effect=RuntimeError("bot down")))
    await h.relay.wait_started()
    await h.send_voice(_voice_event())  # does not raise


# --- Startup ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client",
    [
        FakeTelethonClient(_final("x"), authorized=False),  # missing/expired session
        FakeTelethonClient(_final("x"), me_id=999),  # account not in the allowlist
        FakeTelethonClient(_final("x"), me_exc=errors.SessionRevokedError(None)),  # 401 family
        FakeTelethonClient(_final("x"), me_exc=errors.UserDeactivatedBanError(None)),
        FakeTelethonClient(_final("x"), me_exc=errors.AuthKeyDuplicatedError(None)),
    ],
)
async def test_start_failure_leaves_relay_not_ready_without_raising(
    client: FakeTelethonClient,
) -> None:
    h = Harness(client)
    await h.start()
    assert not h.relay.is_ready
    assert h.relay.not_ready_reason == TranscriptionFailure.SESSION_INVALID
    assert client.handlers == []
    assert client.connect_calls == 1  # an auth failure is not retried
    assert not client.connected  # the client is disconnected after the failure
    await h.relay.stop()


@pytest.mark.asyncio
async def test_network_failure_at_start_is_retried_until_connected() -> None:
    clients = [
        FakeTelethonClient(_final("x"), connect_exc=ConnectionError("no network")),
        FakeTelethonClient(_final("x"), connect_exc=TimeoutError()),
        FakeTelethonClient(_final("x")),
    ]
    relay = MtprotoVoiceRelay(
        lambda: clients.pop(0),
        bot_user_id=BOT_ID,
        allowed_user_ids=[OWNER_ID],
        connect_retry_delay_seconds=0.01,
    )
    await relay.start(AsyncMock())
    assert relay.not_ready_reason == TranscriptionFailure.UNAVAILABLE
    await relay.wait_started()
    assert clients == []
    assert relay.is_ready
    assert relay.not_ready_reason is None
    assert relay.owner_id == OWNER_ID
    assert relay.ready_since is not None
    await relay.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        errors.FloodWaitError(None, 0),
        errors.ServerError(None, "INTERNAL"),
        errors.TimedOutError(None, "TIMEOUT"),
    ],
)
async def test_transient_rpc_error_at_start_is_retried(exc: Exception) -> None:
    clients = [FakeTelethonClient(_final("x"), me_exc=exc), FakeTelethonClient(_final("x"))]
    relay = MtprotoVoiceRelay(
        lambda: clients.pop(0),
        bot_user_id=BOT_ID,
        allowed_user_ids=[OWNER_ID],
        connect_retry_delay_seconds=0.01,
    )
    await relay.start(AsyncMock())
    await relay.wait_started()
    assert clients == []
    assert relay.is_ready


@pytest.mark.asyncio
async def test_flood_wait_at_start_waits_at_least_the_requested_seconds() -> None:
    client = FakeTelethonClient(_final("x"), me_exc=errors.FloodWaitError(None, 7))
    relay = MtprotoVoiceRelay(
        lambda: client,
        bot_user_id=BOT_ID,
        allowed_user_ids=[OWNER_ID],
        connect_retry_delay_seconds=0.01,
    )
    assert await relay._connect_once() == 7.0


@pytest.mark.asyncio
async def test_mid_run_revocation_is_reported_as_invalid_session() -> None:
    h = Harness(FakeTelethonClient(errors.AuthKeyUnregisteredError(None)))
    await h.start()
    await h.send_voice(_voice_event())
    assert h.relay.not_ready_reason == TranscriptionFailure.SESSION_INVALID


@pytest.mark.asyncio
async def test_invalid_session_string_is_a_start_failure() -> None:
    def _broken_factory() -> Any:
        raise ValueError("Not a valid string")

    relay = MtprotoVoiceRelay(_broken_factory, bot_user_id=BOT_ID, allowed_user_ids=[OWNER_ID])
    await relay.start(AsyncMock())
    await relay.wait_started()
    assert not relay.is_ready
    await relay.stop()


@pytest.mark.asyncio
async def test_stop_disconnects_and_cancels_in_flight_work() -> None:
    h = Harness(FakeTelethonClient(_pending()), timeout=30)
    h.relay._poll_interval = 10.0
    await h.start()
    await h.handler("NewMessage")(_voice_event())
    await asyncio.sleep(0)
    await h.relay.stop()
    assert not h.client.connected
    assert h.relay._tasks == set()
    assert h.client.sent == []


# --- Helpers, factory and config ---


def test_split_transcript_short_text_is_one_chunk() -> None:
    assert split_transcript("  hello  ") == ["hello"]


def test_split_transcript_hard_splits_without_spaces() -> None:
    assert split_transcript("a" * 10, limit=4) == ["aaaa", "aaaa", "aa"]


def test_bot_user_id_from_token() -> None:
    assert bot_user_id_from_token("777000111:AAE-secret") == 777000111
    assert bot_user_id_from_token("") is None
    assert bot_user_id_from_token("not-a-token") is None


def _tg_config(**overrides: Any) -> TelegramChannelConfig:
    values: dict[str, Any] = {
        "enabled": True,
        "bot_token": f"{BOT_ID}:secret",
        "allowlist": [OWNER_ID],
        "mtproto_api_id": 12345,
        "mtproto_api_hash": "abc123hash",
        "mtproto_session_string": "1session",
    }
    values.update(overrides)
    return TelegramChannelConfig(**values)


def test_voice_transcription_enabled_requires_all_three_settings() -> None:
    assert _tg_config().voice_transcription_enabled
    assert not _tg_config(mtproto_session_string=None).voice_transcription_enabled
    assert not _tg_config(mtproto_session_string="  ").voice_transcription_enabled
    assert not _tg_config(mtproto_api_id=None, mtproto_api_hash=None).voice_transcription_enabled


def test_build_voice_relay_disabled_without_session() -> None:
    assert build_voice_relay(_tg_config(mtproto_session_string=None)) is None
    assert build_voice_relay(TelegramChannelConfig()) is None


def test_build_voice_relay_when_fully_configured() -> None:
    relay = build_voice_relay(_tg_config(transcription_timeout_seconds=12))
    assert isinstance(relay, MtprotoVoiceRelay)
    assert relay._bot_user_id == BOT_ID
    assert relay._allowed_user_ids == frozenset({OWNER_ID})
    assert relay._timeout_seconds == 12
    assert not relay.is_ready  # nothing connects until start()


def test_factory_client_reconnects_without_limit_and_never_sleeps_on_flood_wait() -> None:
    relay = build_voice_relay(_tg_config())
    assert relay is not None
    with patch("telethon.TelegramClient") as client_cls, patch("telethon.sessions.StringSession"):
        relay._client_factory()
    kwargs = client_cls.call_args.kwargs
    assert kwargs["connection_retries"] is None
    assert kwargs["auto_reconnect"] is True
    assert kwargs["flood_sleep_threshold"] == 0


def test_session_string_is_redacted_in_effective_config() -> None:
    assert ConfigLoader._is_sensitive_key("mtproto_session_string")
    assert ConfigLoader._is_sensitive_key("mtproto_api_hash")
