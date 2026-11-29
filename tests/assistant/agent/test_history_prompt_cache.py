"""Prompt caching of the replayed conversation history (Anthropic cache breakpoints).

The turn adapter runs on a real ``AnthropicModel`` whose HTTP client is a mock
transport, so the assertions are on the exact JSON body sent to the Messages API.
"""

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
from pydantic_ai.messages import (
    BinaryContent,
    CachePoint,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from assistant.agent.pydantic_ai_agent import (
    PydanticAITurnAdapter,
    _cache_settings,
    _with_history_cache_point,
)
from assistant.agent.tools import TurnDeps
from assistant.core.capabilities.catalog import CapabilityCatalog
from assistant.core.config.loader import ConfigLoader
from assistant.core.config.schemas import RuntimeConfig

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"
MODEL = "claude-sonnet-5-5"
MAX_CACHE_BREAKPOINTS = 4  # Anthropic's per-request limit

HISTORY = [
    {"role": "user", "content": "first question"},
    {"role": "assistant", "content": "first answer"},
    {"role": "user", "content": "second question"},
    {"role": "assistant", "content": "second answer"},
]


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> RuntimeConfig:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return ConfigLoader(CONFIG_DIR).load()


def _with_model_config(config: RuntimeConfig, **updates: Any) -> RuntimeConfig:
    return config.model_copy(update={"model": config.model.model_copy(update=updates)})


def _adapter(config: RuntimeConfig) -> PydanticAITurnAdapter:
    return PydanticAITurnAdapter(
        model_id=f"anthropic:{MODEL}",
        max_tokens=256,
        config=config,
        snapshot=CapabilityCatalog(CONFIG_DIR).current(),
    )


def _message_response(content: list[dict[str, Any]], stop_reason: str) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    }


def _recording_model(
    bodies: list[dict[str, Any]], responses: list[dict[str, Any]]
) -> AnthropicModel:
    """AnthropicModel that records every request body and replays canned responses."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=responses[len(bodies) - 1])

    client = AsyncAnthropic(
        api_key="test-key",
        http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    return AnthropicModel(MODEL, provider=AnthropicProvider(anthropic_client=client))


def _block_breakpoints(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every block-level ``cache_control`` in tools, system and messages."""
    blocks: list[Any] = list(body.get("tools", []))
    if isinstance(body.get("system"), list):
        blocks.extend(body["system"])
    for message in body["messages"]:
        if isinstance(message["content"], list):
            blocks.extend(message["content"])
    return [block["cache_control"] for block in blocks if "cache_control" in block]


def _breakpoint_count(body: dict[str, Any]) -> int:
    return len(_block_breakpoints(body)) + (1 if "cache_control" in body else 0)


async def _run(
    adapter: PydanticAITurnAdapter, model: AnthropicModel, messages: list[dict[str, Any]]
) -> str:
    with adapter._agent.override(model=model):
        text, _new, _usage = await adapter.run_turn(
            messages=messages, deps=TurnDeps(), trace_id="trace-cache"
        )
    return text


@pytest.mark.asyncio
async def test_history_breakpoint_on_every_request_of_a_tool_loop_turn(
    config: RuntimeConfig,
) -> None:
    bodies: list[dict[str, Any]] = []
    model = _recording_model(
        bodies,
        [
            _message_response(
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "check_subagent_status",
                        "input": {"task_id": "task-1"},
                    }
                ],
                "tool_use",
            ),
            _message_response([{"type": "text", "text": "done"}], "end_turn"),
        ],
    )
    text = await _run(
        _adapter(config), model, [*HISTORY, {"role": "user", "content": "third question"}]
    )

    assert text == "done"
    assert len(bodies) == 2
    for body in bodies:
        # Automatic caching: the server puts this breakpoint on the last cacheable
        # block and moves it forward, so the replayed history is read from cache.
        assert body["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
        # System prompt and tool definitions keep their own breakpoints.
        assert "cache_control" in body["tools"][-1]
        assert any("cache_control" in block for block in body["system"])
        assert _breakpoint_count(body) <= MAX_CACHE_BREAKPOINTS
    # The second request (after the tool result) replays the whole history.
    texts = json.dumps(bodies[1]["messages"])
    assert "first question" in texts and "second answer" in texts and "toolu_1" in texts


@pytest.mark.asyncio
async def test_history_breakpoint_one_hour_ttl_raises_earlier_breakpoints(
    config: RuntimeConfig,
) -> None:
    bodies: list[dict[str, Any]] = []
    model = _recording_model(
        bodies, [_message_response([{"type": "text", "text": "ok"}], "end_turn")]
    )
    adapter = _adapter(_with_model_config(config, prompt_cache_history_ttl="1h"))
    await _run(adapter, model, [*HISTORY, {"role": "user", "content": "next"}])

    (body,) = bodies
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # Anthropic requires 1h entries before 5m ones: earlier breakpoints are raised.
    assert all(cc.get("ttl") == "1h" for cc in _block_breakpoints(body))
    assert _breakpoint_count(body) <= MAX_CACHE_BREAKPOINTS


@pytest.mark.asyncio
async def test_history_breakpoint_disabled_by_config(config: RuntimeConfig) -> None:
    bodies: list[dict[str, Any]] = []
    model = _recording_model(
        bodies, [_message_response([{"type": "text", "text": "ok"}], "end_turn")]
    )
    adapter = _adapter(_with_model_config(config, prompt_cache_history=False))
    await _run(adapter, model, [*HISTORY, {"role": "user", "content": "next"}])

    (body,) = bodies
    assert "cache_control" not in body
    for message in body["messages"]:
        if isinstance(message["content"], list):
            assert all("cache_control" not in block for block in message["content"])
    # Static prefix caching is unaffected.
    assert "cache_control" in body["tools"][-1]
    assert any("cache_control" in block for block in body["system"])


def test_history_cache_enabled_by_default(config: RuntimeConfig) -> None:
    assert config.model.prompt_cache_history is True
    assert config.model.prompt_cache_history_ttl == "5m"
    assert _cache_settings(f"anthropic:{MODEL}", config.model) == {
        "anthropic_cache_instructions": True,
        "anthropic_cache_tool_definitions": True,
        "anthropic_cache": "5m",
    }
    assert _cache_settings(MODEL, config.model)["anthropic_cache"] == "5m"


@pytest.mark.parametrize("model", ["openai:gpt-5", "google-gla:gemini-2.5-pro", "test"])
def test_no_cache_settings_for_non_anthropic_models(config: RuntimeConfig, model: str) -> None:
    assert _cache_settings(model, config.model) == {}


@pytest.mark.asyncio
async def test_non_anthropic_model_unaffected(config: RuntimeConfig) -> None:
    """A non-Anthropic model class gets no cache breakpoints in its messages."""
    seen: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(parts=[TextPart(content="plain")])

    adapter = _adapter(config)
    with adapter._agent.override(model=FunctionModel(respond)):
        text, _new, _usage = await adapter.run_turn(
            messages=[*HISTORY, {"role": "user", "content": "next"}],
            deps=TurnDeps(),
            trace_id="trace-fn",
        )
    assert text == "plain"
    (messages,) = seen
    assert all(isinstance(m, ModelRequest | ModelResponse) for m in messages)
    assert "cache_control" not in repr(messages)


# ---------------------------------------------------------------------------
# Cross-turn hits: explicit breakpoint after the last replayed user prompt
# ---------------------------------------------------------------------------

LOOKBACK_BLOCKS = 20  # Anthropic checks ~20 blocks back from a breakpoint for a hit


def _tool_rounds(rounds: int) -> list[dict[str, Any]]:
    """Replayed body of a long turn: ``rounds`` tool call/result pairs, then the answer."""
    messages: list[dict[str, Any]] = []
    for i in range(rounds):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "content_blocks": [
                    {"type": "tool_use", "id": f"toolu_{i}", "name": "read", "input": {"i": i}}
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": "",
                "content_blocks": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_{i}",
                        "tool_name": "read",
                        "content": f"result {i}",
                    }
                ],
            }
        )
    messages.append({"role": "assistant", "content": "long turn answer"})
    return messages


def _blocks(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Top-level message content blocks in request order (Anthropic's block positions)."""
    out: list[dict[str, Any]] = []
    for message in body["messages"]:
        if isinstance(message["content"], list):
            out.extend(message["content"])
        else:
            out.append({"type": "text", "text": message["content"]})
    return out


def _without_cache_control(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in block.items() if k != "cache_control"} for block in blocks]


def _message_breakpoints(body: dict[str, Any]) -> list[int]:
    return [i for i, block in enumerate(_blocks(body)) if "cache_control" in block]


async def _first_request(config: RuntimeConfig, messages: list[dict[str, Any]]) -> dict[str, Any]:
    bodies: list[dict[str, Any]] = []
    model = _recording_model(
        bodies, [_message_response([{"type": "text", "text": "ok"}], "end_turn")]
    )
    await _run(_adapter(config), model, messages)
    return bodies[0]


@pytest.mark.asyncio
async def test_next_turn_breakpoint_lands_on_the_entry_the_previous_turn_wrote(
    config: RuntimeConfig,
) -> None:
    # Turn N: its first request's automatic breakpoint caches "history + prompt N".
    prompt_n = {"role": "user", "content": "do a long task"}
    turn_n = await _first_request(config, [*HISTORY, prompt_n])
    entry_n = _blocks(turn_n)

    # Turn N ran 12 tool rounds. Turn N+1 replays it (simplified) and asks again.
    replayed = [*HISTORY, prompt_n, *_tool_rounds(12)]
    turn_next = await _first_request(config, [*replayed, {"role": "user", "content": "follow-up"}])
    blocks = _blocks(turn_next)

    # The replayed prefix is byte-identical to turn N's first request (minus markers).
    assert _without_cache_control(blocks[: len(entry_n)]) == _without_cache_control(entry_n)
    # The explicit breakpoint sits on prompt N: exactly where turn N's entry ends.
    assert _message_breakpoints(turn_next) == [len(entry_n) - 1]
    assert blocks[len(entry_n) - 1]["text"] == "do a long task"
    # The automatic breakpoint (last block) alone would look back too few blocks to
    # reach that entry, so without the explicit one the whole history is rewritten.
    assert len(blocks) - len(entry_n) > LOOKBACK_BLOCKS
    assert turn_next["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert _breakpoint_count(turn_next) == MAX_CACHE_BREAKPOINTS


@pytest.mark.asyncio
async def test_history_breakpoint_stays_on_every_request_of_the_tool_loop(
    config: RuntimeConfig,
) -> None:
    bodies: list[dict[str, Any]] = []
    model = _recording_model(
        bodies,
        [
            _message_response(
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_live",
                        "name": "check_subagent_status",
                        "input": {"task_id": "task-1"},
                    }
                ],
                "tool_use",
            ),
            _message_response([{"type": "text", "text": "done"}], "end_turn"),
        ],
    )
    await _run(_adapter(config), model, [*HISTORY, {"role": "user", "content": "third question"}])

    assert len(bodies) == 2
    for body in bodies:
        (marked,) = _message_breakpoints(body)
        # The last replayed user prompt, not the live prompt or the tool loop.
        assert _blocks(body)[marked]["text"] == "second question"
        assert "cache_control" in body
        assert _breakpoint_count(body) <= MAX_CACHE_BREAKPOINTS


@pytest.mark.asyncio
async def test_history_breakpoint_one_hour_ttl_keeps_ttl_order(config: RuntimeConfig) -> None:
    body = await _first_request(
        _with_model_config(config, prompt_cache_history_ttl="1h"),
        [*HISTORY, *_tool_rounds(3), {"role": "user", "content": "next"}],
    )
    (marked,) = _message_breakpoints(body)
    assert _blocks(body)[marked] == {
        "text": "second question",
        "type": "text",
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }
    # Tools -> system -> messages -> automatic: 1h everywhere, never 5m before 1h.
    assert [cc.get("ttl") for cc in _block_breakpoints(body)] == ["1h", "1h", "1h"]
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert _breakpoint_count(body) == MAX_CACHE_BREAKPOINTS


def _first_user_content(message: ModelMessage) -> Any:
    assert isinstance(message, ModelRequest)
    part = message.parts[0]
    assert isinstance(part, UserPromptPart)
    return part.content


def test_history_cache_point_marks_last_user_prompt_without_mutating_history() -> None:
    image = BinaryContent(data=b"png", media_type="image/png")
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="first")]),
        ModelResponse(parts=[TextPart(content="answer")]),
        ModelRequest(parts=[UserPromptPart(content=["look", image])]),
        ModelResponse(parts=[TextPart(content="seen")]),
    ]
    marked = _with_history_cache_point(history, "1h")

    assert marked[:2] == history[:2] and marked[3] is history[3]
    assert _first_user_content(marked[2]) == ["look", image, CachePoint(ttl="1h")]
    # The caller's history is unchanged.
    assert _first_user_content(history[2]) == ["look", image]
    assert _with_history_cache_point(history[1:2], "5m") == history[1:2]


@pytest.mark.asyncio
async def test_first_turn_has_no_explicit_message_breakpoint(config: RuntimeConfig) -> None:
    body = await _first_request(config, [{"role": "user", "content": "hello"}])
    assert _message_breakpoints(body) == []
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
