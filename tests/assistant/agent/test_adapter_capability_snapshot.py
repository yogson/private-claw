"""PydanticAITurnAdapter: prompt from one capability snapshot, current date and time per turn."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from assistant.agent.adapter_cache import TurnAdapterCache
from assistant.agent.pydantic_ai_agent import (
    PydanticAITurnAdapter,
    _new_messages_to_session_records,
)
from assistant.agent.tools import TurnDeps
from assistant.core.capabilities.schemas import CapabilityDefinition
from assistant.core.config.schemas import (
    AppConfig,
    CapabilitiesPolicyConfig,
    McpServersConfig,
    MemoryConfig,
    ModelConfig,
    RuntimeConfig,
    SchedulerConfig,
    StoreConfig,
    TelegramChannelConfig,
    ToolsConfig,
)
from tests.assistant.capability_helpers import snapshot_of

_MODEL = "anthropic:claude-3-5-sonnet-20241022"


def _config() -> RuntimeConfig:
    return RuntimeConfig(
        app=AppConfig(data_root="/tmp", timezone="UTC"),
        telegram=TelegramChannelConfig(),
        model=ModelConfig(default_model_id="x", model_allowlist=["x"]),
        capabilities=CapabilitiesPolicyConfig(enabled_capabilities=["a"]),
        tools=ToolsConfig(),
        mcp_servers=McpServersConfig(),
        scheduler=SchedulerConfig(),
        store=StoreConfig(),
        memory=MemoryConfig(api_key="test"),
    )


@pytest.fixture(autouse=True)
def _anthropic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # The Anthropic provider is built eagerly; no request is ever sent.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def test_system_prompt_comes_from_snapshot_and_has_no_date() -> None:
    snapshot = snapshot_of({"a": CapabilityDefinition(capability_id="a", prompt="PROMPT-A")})
    adapter = PydanticAITurnAdapter(_MODEL, 256, config=_config(), snapshot=snapshot)
    assert "PROMPT-A" in adapter.system_prompt
    assert "Current date" not in adapter.system_prompt
    assert adapter.capability_revision == 1


def test_adapter_requires_snapshot() -> None:
    with pytest.raises(ValueError, match="snapshot"):
        PydanticAITurnAdapter(_MODEL, 256, config=_config())


def _config_with_timezone(timezone: str) -> RuntimeConfig:
    config = _config()
    config.app.timezone = timezone
    return config


async def test_datetime_is_computed_per_turn_on_a_cached_adapter() -> None:
    """Date/timezone go in the instructions, the time in the prompt; neither is stored."""
    now = [datetime(2026, 3, 1, 20, 59, tzinfo=UTC)]
    seen: list[tuple[str | None, object]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        prompt = [p for p in request.parts if isinstance(p, UserPromptPart)][-1]
        seen.append((info.instructions, prompt.content))
        return ModelResponse(parts=[TextPart(content="ok")])

    config = _config_with_timezone("Europe/Moscow")
    snapshot = snapshot_of({"a": CapabilityDefinition(capability_id="a", prompt="PROMPT-A")})
    cache = TurnAdapterCache(_MODEL, 256, base_config=config, snapshot=snapshot)
    adapter = cache.get_or_build(config, snapshot)
    adapter._clock = lambda: now[0]  # frozen clock (the cache builds the adapter)
    prompt_before = adapter.system_prompt

    deps = TurnDeps()
    new_messages: list[ModelMessage] = []
    with adapter._agent.override(model=FunctionModel(respond)):
        _text, new, _usage = await adapter.run_turn(
            messages=[{"role": "user", "content": "hi"}], deps=deps, trace_id="t"
        )
        new_messages += new
        now[0] += timedelta(minutes=66)
        assert cache.get_or_build(config, snapshot) is adapter  # same cached adapter
        _text, new, _usage = await adapter.run_turn(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "again"},
            ],
            deps=deps,
            trace_id="t",
        )
        new_messages += new

    tz = "Europe/Moscow (UTC+03:00)"
    note_1 = f"<system-reminder>\nCurrent local time: 2026-03-01 23:59 {tz}.\n</system-reminder>"
    note_2 = f"<system-reminder>\nCurrent local time: 2026-03-02 01:05 {tz}.\n</system-reminder>"
    hint = "The current local time is given with the user's latest message."
    assert [instructions for instructions, _ in seen] == [
        f"Current date: 2026-03-01 (Sunday), timezone {tz}. {hint}",
        f"Current date: 2026-03-02 (Monday), timezone {tz}. {hint}",
    ]
    assert [content[-1] for _, content in seen] == [note_1, note_2]  # type: ignore[index]
    assert adapter.system_prompt == prompt_before  # static prompt stays byte-stable

    # The run's messages carry the note; the session records built from them must not.
    assert note_1.replace("\n", "\\n") in repr(new_messages)  # repr escapes newlines
    records = _new_messages_to_session_records(
        new_messages,
        session_id="s",
        turn_id="t",
        timestamp=now[0],
        assistant_msg_id="m",
    )
    stored = json.dumps([r.model_dump(mode="json") for r in records])
    assert records and "ok" in stored
    assert "Current local time" not in stored and "Current date" not in stored


def test_invalid_timezone_falls_back_to_utc() -> None:
    snapshot = snapshot_of({"a": CapabilityDefinition(capability_id="a", prompt="PROMPT-A")})
    adapter = PydanticAITurnAdapter(
        _MODEL,
        256,
        config=_config_with_timezone("Not/AZone"),
        snapshot=snapshot,
        clock=lambda: datetime(2026, 12, 3, 14, 5, tzinfo=UTC),
    )
    assert adapter._date_instruction().startswith(
        "Current date: 2026-12-03 (Thursday), timezone UTC (UTC+00:00)."
    )
