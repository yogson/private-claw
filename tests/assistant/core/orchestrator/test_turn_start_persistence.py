"""The user message is persisted at turn start (in-flight turn record, issue #104).

Real ``FilesystemSessionStore`` and ``Orchestrator``, mocked model adapter.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from assistant.agent.pydantic_ai_agent import PydanticAITurnAdapter
from assistant.core.config.schemas import (
    AppConfig,
    CapabilitiesPolicyConfig,
    CompactionConfig,
    McpServersConfig,
    MemoryConfig,
    ModelConfig,
    RuntimeConfig,
    SchedulerConfig,
    StoreConfig,
    TelegramChannelConfig,
    ToolsConfig,
)
from assistant.core.events.models import EventSource, EventType, OrchestratorEvent
from assistant.core.orchestrator.service import Orchestrator
from assistant.store.facade import StoreFacade
from assistant.store.filesystem.replay import INTERRUPTED_TURN_MARKER
from assistant.store.filesystem.session import FilesystemSessionStore
from assistant.store.models import SessionRecord, SessionRecordType

_SESSION = "tg:123"
_MODEL = "claude-3-5-sonnet-20241022"


class _ProcessKilled(BaseException):
    """Stands in for the process dying mid-turn: no end-of-turn writer runs."""


def _config() -> RuntimeConfig:
    return RuntimeConfig(
        app=AppConfig(data_root="/tmp", timezone="UTC"),
        telegram=TelegramChannelConfig(enabled=False, bot_token="", allowlist=[]),
        model=ModelConfig(
            default_model_id=_MODEL, model_allowlist=[_MODEL], max_tokens_default=1024
        ),
        capabilities=CapabilitiesPolicyConfig(
            enabled_capabilities=["assistant"], denied_capabilities=[]
        ),
        tools=ToolsConfig(),
        mcp_servers=McpServersConfig(),
        scheduler=SchedulerConfig(),
        store=StoreConfig(lock_ttl_seconds=30, idempotency_retention_seconds=86400),
        memory=MemoryConfig(api_key="test"),
    )


def _event(event_id: str, text: str) -> OrchestratorEvent:
    return OrchestratorEvent(
        event_id=event_id,
        event_type=EventType.USER_TEXT_MESSAGE,
        source=EventSource.TELEGRAM,
        session_id=_SESSION,
        user_id="123",
        created_at=datetime.now(UTC),
        trace_id=f"trace-{event_id}",
        text=text,
    )


def _session_factory() -> MagicMock:
    factory = MagicMock()
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=ctx)
    ctx.__aexit__ = AsyncMock(return_value=None)
    factory.resume = AsyncMock(return_value=ctx)
    factory.persist_state = AsyncMock(return_value=True)
    return factory


def _orchestrator(
    sessions: FilesystemSessionStore, adapter: MagicMock, **kwargs: Any
) -> Orchestrator:
    store = MagicMock()
    store.sessions = sessions
    idempotency = MagicMock()
    idempotency.build_key = lambda s, e: f"{s}:{e}"
    idempotency.check_and_register = AsyncMock(return_value=(False, None))
    return Orchestrator(
        store=store,
        config=kwargs.pop("config", None) or _config(),
        idempotency=idempotency,
        pydantic_ai_adapter=adapter,
        session_factory=_session_factory(),
        **kwargs,
    )


def _adapter(run_turn: Callable[..., Awaitable[Any]]) -> MagicMock:
    adapter = MagicMock(spec=PydanticAITurnAdapter)
    adapter.run_turn = AsyncMock(side_effect=run_turn)
    return adapter


async def _reply(**_: Any) -> tuple[str, list[Any], None]:
    return "ok", [], None


def _sent(adapter: MagicMock, call: int = -1) -> list[dict[str, Any]]:
    """Messages sent to the model by the adapter call ``call``."""
    messages: list[dict[str, Any]] = adapter.run_turn.call_args_list[call].kwargs["messages"]
    return messages


def _user_messages(records: list[SessionRecord], turn_id: str) -> list[SessionRecord]:
    return [
        r
        for r in records
        if r.record_type == SessionRecordType.USER_MESSAGE and r.turn_id == turn_id
    ]


def _contents(records: list[SessionRecord]) -> list[str]:
    return [str(r.payload.get("content")) for r in records]


@pytest.mark.asyncio
async def test_second_reader_mid_turn_sees_the_in_flight_user_message(tmp_path: Path) -> None:
    sessions = FilesystemSessionStore(tmp_path)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def _slow(**_: Any) -> tuple[str, list[Any], None]:
        entered.set()
        await release.wait()
        return "the reply", [], None

    orch = _orchestrator(sessions, _adapter(_slow))
    turn = asyncio.create_task(orch.execute_turn(_event("ev-1", "accept all")))
    await asyncio.wait_for(entered.wait(), 5)

    mid_turn = await sessions.replay_for_turn(_SESSION, 200)
    assert _contents(mid_turn) == ["accept all", INTERRUPTED_TURN_MARKER]

    release.set()
    result = await turn
    assert result is not None and result.text == "the reply"
    stored = await sessions.read_session(_SESSION)
    (user,) = _user_messages(stored, "ev-1")
    assert user.sequence == min(r.sequence for r in stored if r.turn_id == "ev-1")
    assert _contents(await sessions.replay_for_turn(_SESSION, 200)) == [
        "accept all",
        "the reply",
    ]


@pytest.mark.asyncio
async def test_crash_mid_turn_keeps_the_user_message_for_the_next_turn(tmp_path: Path) -> None:
    """An error no handler persists (here: a network error) used to lose the message."""
    sessions = FilesystemSessionStore(tmp_path)

    async def _crash(**_: Any) -> None:
        raise ConnectionError("network down")

    orch = _orchestrator(sessions, _adapter(_crash))
    with pytest.raises(ConnectionError):
        await orch.execute_turn(_event("ev-1", "remember this"))

    adapter = _adapter(_reply)
    orch = _orchestrator(sessions, adapter)
    await orch.execute_turn(_event("ev-2", "and then?"))

    assert [m["content"] for m in _sent(adapter)] == [
        "remember this",
        INTERRUPTED_TURN_MARKER,
        "and then?",
    ]
    assert [m["role"] for m in _sent(adapter)] == ["user", "assistant", "user"]


@pytest.mark.asyncio
async def test_restart_mid_turn_replays_the_message_as_interrupted(tmp_path: Path) -> None:
    """The process dies mid-turn; startup recovery closes the turn as interrupted and
    the next turn sees the message with the same replayed prefix as before recovery."""
    data_root = tmp_path
    sessions = FilesystemSessionStore(data_root / "runtime" / "sessions")

    async def _killed(**_: Any) -> None:
        raise _ProcessKilled

    first = _adapter(_reply)
    orch = _orchestrator(sessions, first)
    await orch.execute_turn(_event("ev-0", "hello"))
    orch = _orchestrator(sessions, _adapter(_killed))
    with pytest.raises(_ProcessKilled):
        await orch.execute_turn(_event("ev-1", "long task please"))

    stored = await sessions.read_session(_SESSION)
    assert _contents(_user_messages(stored, "ev-1")) == ["long task please"]
    before_recovery = await sessions.replay_for_turn(_SESSION, 200)

    facade = StoreFacade(data_root, enable_runtime_manager=False, enable_session_metadata=False)
    marker = await facade.run_recovery_scan()
    assert marker.issues_repaired == 1
    sessions = FilesystemSessionStore(data_root / "runtime" / "sessions")
    assert await sessions.replay_for_turn(_SESSION, 200) == before_recovery

    adapter = _adapter(_reply)
    orch = _orchestrator(sessions, adapter)
    await orch.execute_turn(_event("ev-2", "are you there?"))
    assert [m["content"] for m in _sent(adapter)] == [
        "hello",
        "ok",
        "long task please",
        INTERRUPTED_TURN_MARKER,
        "are you there?",
    ]


@pytest.mark.asyncio
async def test_completed_turn_has_its_user_message_exactly_once(tmp_path: Path) -> None:
    sessions = FilesystemSessionStore(tmp_path)
    adapter = _adapter(_reply)
    orch = _orchestrator(sessions, adapter)
    await orch.execute_turn(_event("ev-1", "hi"))
    # The turn's own request does not see its persisted message twice.
    assert [m["content"] for m in _sent(adapter)] == ["hi"]
    await orch.execute_turn(_event("ev-2", "again"))

    stored = await sessions.read_session(_SESSION)
    assert len(_user_messages(stored, "ev-1")) == 1
    assert len(_user_messages(stored, "ev-2")) == 1
    assert [m["content"] for m in _sent(adapter)] == ["hi", "ok", "again"]
    assert INTERRUPTED_TURN_MARKER not in _contents(await sessions.replay_for_turn(_SESSION, 200))


@pytest.mark.asyncio
async def test_consecutive_turns_keep_a_byte_identical_prefix(tmp_path: Path) -> None:
    """What a turn sends (history + its user message) is the prefix of the next turn's
    request, so the explicit cache point on the last replayed user message hits; also
    after an interrupted turn."""
    sessions = FilesystemSessionStore(tmp_path)
    adapter = _adapter(_reply)
    orch = _orchestrator(sessions, adapter)
    await orch.execute_turn(_event("ev-1", "one"))
    await orch.execute_turn(_event("ev-2", "two"))
    assert _sent(adapter, 1)[: len(_sent(adapter, 0))] == _sent(adapter, 0)

    async def _crash(**kwargs: Any) -> None:
        crashed.extend(kwargs["messages"])
        raise ConnectionError("network down")

    crashed: list[dict[str, Any]] = []
    await_crash = _orchestrator(sessions, _adapter(_crash))
    with pytest.raises(ConnectionError):
        await await_crash.execute_turn(_event("ev-3", "three"))
    await orch.execute_turn(_event("ev-4", "four"))
    after_crash = _sent(adapter)
    assert after_crash[: len(crashed)] == crashed
    assert after_crash[len(crashed)]["content"] == INTERRUPTED_TURN_MARKER


@pytest.mark.asyncio
async def test_cancelled_turn_persists_its_user_message_once(tmp_path: Path) -> None:
    """/stop: the cancel handler writes the turn's user message again; it is not doubled."""
    sessions = FilesystemSessionStore(tmp_path)
    entered = asyncio.Event()

    async def _hang(**_: Any) -> None:
        entered.set()
        await asyncio.Event().wait()

    orch = _orchestrator(sessions, _adapter(_hang))
    turn = asyncio.create_task(orch.execute_turn(_event("ev-1", "stop me")))
    await asyncio.wait_for(entered.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    stored = await sessions.read_session(_SESSION)
    assert len(_user_messages(stored, "ev-1")) == 1
    assert _contents(await sessions.replay_for_turn(_SESSION, 200)) == [
        "stop me",
        "[Turn cancelled by user]",
    ]


@pytest.mark.asyncio
async def test_turn_start_compaction_never_sees_the_current_message(tmp_path: Path) -> None:
    """Compaction at turn start summarizes an interrupted turn once and runs before the
    current turn's message is persisted, so it neither summarizes nor drops it."""
    sessions = FilesystemSessionStore(tmp_path)

    async def _crash(**_: Any) -> None:
        raise ConnectionError("network down")

    orch = _orchestrator(sessions, _adapter(_crash))
    with pytest.raises(ConnectionError):
        await orch.execute_turn(_event("ev-0", "interrupted ask"))
    plain = _adapter(_reply)
    orch = _orchestrator(sessions, plain)
    for i in range(1, 4):
        await orch.execute_turn(_event(f"ev-{i}", f"ask {i}"))

    config = _config()
    config.compaction = CompactionConfig(
        enabled=True,
        token_threshold=10_000,
        min_turns_before_compact=2,
        keep_recent_turns=2,
        max_compactions=3,
    )
    summarizer = AsyncMock()
    summarizer.summarize = AsyncMock(return_value="Summary.")
    adapter = _adapter(_reply)
    with patch(
        "assistant.core.orchestrator.service.ChatCompactionService", return_value=summarizer
    ):
        orch = _orchestrator(sessions, adapter, config=config)
    orch._usage_service = None  # noqa: SLF001
    with patch(
        "assistant.core.orchestrator.service.calculate_session_total_tokens",
        AsyncMock(return_value=1_000_000),
    ):
        await orch.execute_turn(_event("ev-4", "current ask"))

    summarizer.summarize.assert_awaited_once()
    summarized = [m.content for m in summarizer.summarize.call_args.args[0]]
    assert summarized.count("interrupted ask") == 1
    assert "current ask" not in summarized
    stored = await sessions.read_session(_SESSION)
    assert _contents(_user_messages(stored, "ev-4")) == ["current ask"]
    assert [m["content"] for m in _sent(adapter)][-5:] == [
        "ask 2",
        "ok",
        "ask 3",
        "ok",
        "current ask",
    ]
