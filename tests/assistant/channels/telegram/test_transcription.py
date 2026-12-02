"""
Unit tests for VoiceTranscriptionService, TelethonTranscriptionWorker and the
bot-side handling of voice updates (TelegramIngress / TelegramAdapter).
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from telethon import errors
from telethon.tl.functions.messages import TranscribeAudioRequest
from telethon.tl.types import PeerUser, UpdateTranscribedAudio
from telethon.tl.types.messages import TranscribedAudio

from assistant.channels.telegram.adapter import TelegramAdapter
from assistant.channels.telegram.allowlist import AllowlistGuard, UnauthorizedUserError
from assistant.channels.telegram.ingestion.interfaces import (
    TranscriptionError,
    TranscriptionFailure,
    TranscriptionWorkerInterface,
    VoiceRelayInterface,
)
from assistant.channels.telegram.ingestion.mtproto_worker import (
    TelethonTranscriptionWorker,
    map_rpc_error,
)
from assistant.channels.telegram.ingestion.transcription import VoiceTranscriptionService
from assistant.channels.telegram.ingress import _VOICE_MISSING_TRANSCRIPT, TelegramIngress
from assistant.channels.telegram.models import EventType
from assistant.core.config.schemas import TelegramChannelConfig

# --- Helpers ---


def _make_voice_update(
    user_id: int = 123456,
    file_id: str = "voice_abc",
    duration: int = 5,
    message_id: int = 10,
    chat_id: int | None = None,
) -> dict[str, Any]:
    return {
        "update_id": 500,
        "message": {
            "message_id": message_id,
            "from": {"id": user_id},
            "chat": {"id": user_id if chat_id is None else chat_id},
            "date": 1700000000,
            "voice": {"file_id": file_id, "duration": duration},
        },
    }


def _make_text_update(user_id: int = 123456, text: str = "hello") -> dict[str, Any]:
    return {
        "update_id": 501,
        "message": {
            "message_id": 11,
            "from": {"id": user_id},
            "chat": {"id": user_id},
            "date": 1700000000,
            "text": text,
        },
    }


class _StubWorker(TranscriptionWorkerInterface):
    """Test double that returns a preset result."""

    def __init__(self, result: str | None = "hello world", delay: float = 0.0) -> None:
        self._result = result
        self._delay = delay

    async def transcribe(self, peer: object, msg_id: int) -> str | None:
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._result


class _RaisingWorker(TranscriptionWorkerInterface):
    """Test double that raises on transcription."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def transcribe(self, peer: object, msg_id: int) -> str | None:
        raise self._exc


class _FakeRpcClient:
    """Telethon client double: ``await client(request)`` returns queued results."""

    def __init__(self, *results: object) -> None:
        self._results = list(results)
        self.requests: list[Any] = []

    async def __call__(self, request: Any) -> Any:
        self.requests.append(request)
        result = self._results.pop(0) if len(self._results) > 1 else self._results[0]
        if isinstance(result, BaseException):
            raise result
        return result


def _final(text: str, transcription_id: int = 7) -> TranscribedAudio:
    return TranscribedAudio(transcription_id=transcription_id, text=text, pending=None)


def _pending(transcription_id: int = 7, text: str = "") -> TranscribedAudio:
    return TranscribedAudio(transcription_id=transcription_id, text=text, pending=True)


async def _wait_for_waiter(worker: TelethonTranscriptionWorker) -> None:
    for _ in range(100):
        if worker._waiters:
            return
        await asyncio.sleep(0.001)
    raise AssertionError("worker never registered a waiter")


# Date of the voice updates built by _make_voice_update.
_VOICE_DATE = datetime.fromtimestamp(1700000000, tz=UTC)


class _Relay(VoiceRelayInterface):
    def __init__(
        self,
        ready: bool,
        *,
        owner_id: int | None = 123456,
        ready_since: datetime | None = _VOICE_DATE - timedelta(seconds=60),
        reason: TranscriptionFailure | None = TranscriptionFailure.UNAVAILABLE,
    ) -> None:
        self.ready = ready
        self._owner_id = owner_id
        self._ready_since = ready_since
        self._reason = reason

    @property
    def is_ready(self) -> bool:
        return self.ready

    @property
    def owner_id(self) -> int | None:
        return self._owner_id

    @property
    def ready_since(self) -> datetime | None:
        return self._ready_since

    @property
    def not_ready_reason(self) -> TranscriptionFailure | None:
        return None if self.ready else self._reason


def _config() -> TelegramChannelConfig:
    return TelegramChannelConfig(
        enabled=True, bot_token="12345:test-token", allowlist=[123456, 222222]
    )


# --- VoiceTranscriptionService tests ---


class TestVoiceTranscriptionService:
    @pytest.mark.asyncio
    async def test_success_returns_transcript_and_no_reason(self) -> None:
        svc = VoiceTranscriptionService(_StubWorker("hey there"), timeout_seconds=5)
        text, reason = await svc.transcribe("peer", 3, "trace1")
        assert text == "hey there"
        assert reason is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("result", [None, "", "   "])
    async def test_empty_result_returns_empty_reason(self, result: str | None) -> None:
        svc = VoiceTranscriptionService(_StubWorker(result), timeout_seconds=5)
        text, reason = await svc.transcribe("peer", 3, "trace1")
        assert text is None
        assert reason == TranscriptionFailure.EMPTY

    @pytest.mark.asyncio
    async def test_timeout_returns_timeout_reason(self) -> None:
        svc = VoiceTranscriptionService(_StubWorker(delay=0.5), timeout_seconds=0.01)
        text, reason = await svc.transcribe("peer", 3, "trace1")
        assert text is None
        assert reason == TranscriptionFailure.TIMEOUT

    @pytest.mark.asyncio
    async def test_known_failure_keeps_its_reason(self) -> None:
        exc = TranscriptionError(TranscriptionFailure.PREMIUM_REQUIRED, "PREMIUM_ACCOUNT_REQUIRED")
        svc = VoiceTranscriptionService(_RaisingWorker(exc), timeout_seconds=5)
        text, reason = await svc.transcribe("peer", 3, "trace1")
        assert text is None
        assert reason == TranscriptionFailure.PREMIUM_REQUIRED

    @pytest.mark.asyncio
    async def test_unexpected_exception_returns_error_reason(self) -> None:
        svc = VoiceTranscriptionService(_RaisingWorker(ValueError("bad")), timeout_seconds=5)
        text, reason = await svc.transcribe("peer", 3, "trace1")
        assert text is None
        assert reason == TranscriptionFailure.ERROR

    def test_default_timeout_is_30_seconds(self) -> None:
        assert VoiceTranscriptionService(_StubWorker())._timeout == 30
        assert TelegramChannelConfig().transcription_timeout_seconds == 30


# --- TelethonTranscriptionWorker tests ---


class TestTelethonTranscriptionWorker:
    @pytest.mark.asyncio
    async def test_final_result_returns_text_with_user_side_msg_id(self) -> None:
        client = _FakeRpcClient(_final("hello"))
        worker = TelethonTranscriptionWorker(client)
        assert await worker.transcribe("peer", 42) == "hello"
        request = client.requests[0]
        assert isinstance(request, TranscribeAudioRequest)
        assert request.peer == "peer"
        assert request.msg_id == 42

    @pytest.mark.asyncio
    async def test_pending_resolved_by_transcribed_audio_update(self) -> None:
        client = _FakeRpcClient(_pending(transcription_id=9))
        worker = TelethonTranscriptionWorker(client, poll_interval_seconds=10.0)
        task = asyncio.create_task(worker.transcribe("peer", 42))
        await _wait_for_waiter(worker)
        # A partial (still pending) update does not finish the wait.
        worker.on_transcribed_audio(
            UpdateTranscribedAudio(
                peer=PeerUser(1), msg_id=42, transcription_id=9, text="hel", pending=True
            )
        )
        await asyncio.sleep(0)
        assert not task.done()
        worker.on_transcribed_audio(
            UpdateTranscribedAudio(peer=PeerUser(1), msg_id=42, transcription_id=9, text="hello")
        )
        assert await asyncio.wait_for(task, timeout=1) == "hello"
        assert worker._waiters == {}
        assert len(client.requests) == 1

    @pytest.mark.asyncio
    async def test_pending_resolved_by_polling(self) -> None:
        client = _FakeRpcClient(_pending(), _pending(), _final("polled"))
        worker = TelethonTranscriptionWorker(client, poll_interval_seconds=0.01)
        assert await asyncio.wait_for(worker.transcribe("peer", 42), timeout=1) == "polled"
        assert len(client.requests) == 3

    @pytest.mark.asyncio
    async def test_pending_wait_cancelled_by_caller_timeout_drops_waiter(self) -> None:
        worker = TelethonTranscriptionWorker(_FakeRpcClient(_pending()), poll_interval_seconds=10)
        svc = VoiceTranscriptionService(worker, timeout_seconds=0.05)
        text, reason = await svc.transcribe("peer", 42, "trace")
        assert (text, reason) == (None, TranscriptionFailure.TIMEOUT)
        assert worker._waiters == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("exc", "reason"),
        [
            (errors.PremiumAccountRequiredError(None), TranscriptionFailure.PREMIUM_REQUIRED),
            (errors.FloodWaitError(None, capture=30), TranscriptionFailure.QUOTA_EXCEEDED),
            (errors.AuthKeyUnregisteredError(None), TranscriptionFailure.SESSION_INVALID),
            (errors.SessionRevokedError(None), TranscriptionFailure.SESSION_INVALID),
            (errors.MsgIdInvalidError(None), TranscriptionFailure.ERROR),
            (ConnectionError("down"), TranscriptionFailure.UNAVAILABLE),
        ],
    )
    async def test_errors_are_mapped(self, exc: Exception, reason: TranscriptionFailure) -> None:
        worker = TelethonTranscriptionWorker(_FakeRpcClient(exc))
        with pytest.raises(TranscriptionError) as raised:
            await worker.transcribe("peer", 42)
        assert raised.value.reason == reason
        assert map_rpc_error(exc) == reason


# --- Bot-side voice handling (ingress + adapter) ---


class TestIngressVoice:
    def test_voice_without_inline_transcript_gets_fallback_text(self) -> None:
        ingress = TelegramIngress(AllowlistGuard([123456]))
        event = ingress.normalize(_make_voice_update())
        assert event is not None
        assert event.event_type == EventType.USER_VOICE_MESSAGE
        assert event.text == _VOICE_MISSING_TRANSCRIPT
        assert event.voice is not None
        assert event.voice.transcript_text is None

    def test_unsupported_update_returns_none(self) -> None:
        ingress = TelegramIngress(AllowlistGuard([123456]))
        assert ingress.normalize({"edited_message": {}}) is None


class TestAdapterVoiceRelay:
    @pytest.mark.asyncio
    async def test_feature_disabled_keeps_old_voice_behaviour(self) -> None:
        adapter = TelegramAdapter(_config())
        with patch.object(adapter, "send_notice", new_callable=AsyncMock) as notice:
            event = await adapter.process_update_async(_make_voice_update())
        assert event is not None
        assert event.event_type == EventType.USER_VOICE_MESSAGE
        assert event.text == _VOICE_MISSING_TRANSCRIPT
        notice.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_voice_dropped_when_relay_ready(self) -> None:
        adapter = TelegramAdapter(_config(), voice_relay=_Relay(ready=True))
        with patch.object(adapter, "send_notice", new_callable=AsyncMock) as notice:
            event = await adapter.process_update_async(_make_voice_update())
        assert event is None  # never reaches the agent; the relay resends it as text
        notice.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_voice_dropped_with_error_notice_when_relay_not_ready(self) -> None:
        adapter = TelegramAdapter(_config(), voice_relay=_Relay(ready=False))
        with patch.object(adapter, "send_notice", new_callable=AsyncMock) as notice:
            event = await adapter.process_update_async(_make_voice_update())
        assert event is None
        notice.assert_awaited_once()
        chat_id, text, _trace_id = notice.await_args.args
        assert chat_id == 123456
        assert "not transcribed" in text
        assert "not connected" in text

    @pytest.mark.asyncio
    async def test_not_ready_notice_uses_the_relay_failure_reason(self) -> None:
        relay = _Relay(ready=False, reason=TranscriptionFailure.SESSION_INVALID)
        adapter = TelegramAdapter(_config(), voice_relay=relay)
        with patch.object(adapter, "send_notice", new_callable=AsyncMock) as notice:
            assert await adapter.process_update_async(_make_voice_update()) is None
        assert "make telegram-login" in notice.await_args.args[1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("update", "relay"),
        [
            # another allowlisted user, not the session owner
            (_make_voice_update(user_id=222222), _Relay(ready=True)),
            # the owner's voice in a group chat
            (_make_voice_update(chat_id=-100500), _Relay(ready=True)),
            # sent before the relay became ready (getUpdates backlog)
            (
                _make_voice_update(),
                _Relay(ready=True, ready_since=_VOICE_DATE + timedelta(seconds=1)),
            ),
            # owner not known yet
            (_make_voice_update(), _Relay(ready=True, owner_id=None)),
        ],
    )
    async def test_voice_not_handled_by_relay_gets_error_notice(
        self, update: dict[str, Any], relay: _Relay
    ) -> None:
        adapter = TelegramAdapter(_config(), voice_relay=relay)
        with patch.object(adapter, "send_notice", new_callable=AsyncMock) as notice:
            event = await adapter.process_update_async(update)
        assert event is None  # never reaches the agent
        notice.assert_awaited_once()
        chat_id, text, _trace_id = notice.await_args.args
        assert chat_id == update["message"]["chat"]["id"]
        assert "not transcribed" in text

    @pytest.mark.asyncio
    async def test_voice_sent_at_ready_moment_is_relayed_silently(self) -> None:
        # Relay ready 0.7 s into the voice's second; the Bot API date has no microseconds.
        relay = _Relay(ready=True, ready_since=_VOICE_DATE + timedelta(microseconds=700_000))
        adapter = TelegramAdapter(_config(), voice_relay=relay)
        with patch.object(adapter, "send_notice", new_callable=AsyncMock) as notice:
            assert await adapter.process_update_async(_make_voice_update()) is None
        notice.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_resent_transcript_text_passes_as_ordinary_text(self) -> None:
        adapter = TelegramAdapter(_config(), voice_relay=_Relay(ready=True))
        event = await adapter.process_update_async(_make_text_update(text="from voice"))
        assert event is not None
        assert event.event_type == EventType.USER_TEXT_MESSAGE
        assert event.text == "from voice"

    @pytest.mark.asyncio
    async def test_voice_from_unknown_user_rejected_without_notice(self) -> None:
        adapter = TelegramAdapter(_config(), voice_relay=_Relay(ready=False))
        with (
            patch.object(adapter, "send_notice", new_callable=AsyncMock) as notice,
            pytest.raises(UnauthorizedUserError),
        ):
            await adapter.process_update_async(_make_voice_update(user_id=999))
        notice.assert_not_awaited()

    def test_sync_path_drops_voice_too(self) -> None:
        adapter = TelegramAdapter(_config(), voice_relay=_Relay(ready=True))
        assert adapter.process_update(_make_voice_update()) is None

    @pytest.mark.asyncio
    async def test_send_notice_sends_plain_text_to_chat(self) -> None:
        adapter = TelegramAdapter(_config())
        with patch.object(adapter._egress, "send", new_callable=AsyncMock) as send:
            await adapter.send_notice(123456, "oops", "trace-1")
        response, chat_id = send.await_args.args
        assert chat_id == 123456
        assert response.text == "oops"
        assert response.plain_text is True
        assert response.trace_id == "trace-1"
