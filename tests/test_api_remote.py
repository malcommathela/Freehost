import json
from typing import Any, AsyncIterator

from fastapi.testclient import TestClient

from freehost.api import create_app
from freehost.config import Settings
from freehost.errors import RuntimeUnavailable


class FakeRuntime:
    name = "freehost-test"

    def __init__(self) -> None:
        self.closed = False

    async def list_models(self) -> list[dict[str, Any]]:
        return [{"id": self.name, "object": "model", "owned_by": "freehost"}]

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        try:
            for text in ("Hello", " from", " FreeHost"):
                yield {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "model": "remote/model",
                    "choices": [
                        {"index": 0, "delta": {"content": text}, "finish_reason": None}
                    ],
                }
            yield {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "remote/model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            }
        finally:
            self.closed = True

    async def complete_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": "remote/model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from FreeHost"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 3},
        }


def client_for(runtime):
    settings = Settings(
        runtime="colab",
        model="remote/model",
        model_id="freehost-test",
    )
    return TestClient(create_app(settings, runtime=runtime))


def test_openai_stream_is_forwarded_incrementally():
    runtime = FakeRuntime()
    client = client_for(runtime)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    assert '"content": "Hello"' in body
    assert '"content": " from"' in body
    assert '"content": " FreeHost"' in body
    assert '"model": "freehost-test"' in body
    assert "data: [DONE]" in body
    assert runtime.closed


def test_openai_non_streaming_completion():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello from FreeHost"
    assert response.json()["model"] == "freehost-test"


def test_unknown_model_is_rejected_without_calling_remote():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/chat/completions",
        json={"model": "other", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 404


def test_streaming_failure_before_first_chunk_returns_503():
    class Broken(FakeRuntime):
        async def stream_chat(self, payload):
            raise RuntimeUnavailable("runtime lost")
            yield {}

    client = client_for(Broken())
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 503
    assert "runtime lost" in response.json()["detail"]


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    event = None
    for line in text.splitlines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            events.append((event, json.loads(line[6:])))
    return events


def test_anthropic_stream_events_are_valid_and_incremental():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "message_start"
    assert kinds[1] == "content_block_start"
    assert "content_block_delta" in kinds
    assert kinds[-2:] == ["message_delta", "message_stop"]
    text = "".join(
        payload["delta"]["text"]
        for kind, payload in events
        if kind == "content_block_delta"
    )
    assert text == "Hello from FreeHost"


def test_anthropic_non_streaming_message():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 64,
            "system": "Be brief.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "message"
    assert body["content"][0]["text"] == "Hello from FreeHost"
    assert body["usage"]["output_tokens"] == 3


def test_anthropic_count_tokens():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/messages/count_tokens",
        json={"model": "claude-test", "messages": [{"role": "user", "content": "12345678"}]},
    )
    assert response.status_code == 200
    assert response.json()["input_tokens"] == 2


TOOL_CALL = {
    "id": "call_test_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"},
}


class ToolRuntime(FakeRuntime):
    def __init__(self) -> None:
        super().__init__()
        self.payloads = []

    async def stream_chat(self, payload):
        self.payloads.append(payload)
        yield {
            "id": "chatcmpl-tool",
            "object": "chat.completion.chunk",
            "model": "remote/model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, **TOOL_CALL}]},
                    "finish_reason": None,
                }
            ],
        }
        yield {
            "id": "chatcmpl-tool",
            "object": "chat.completion.chunk",
            "model": "remote/model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
        }

    async def complete_chat(self, payload):
        return {
            "id": "chatcmpl-tool",
            "object": "chat.completion",
            "model": "remote/model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [TOOL_CALL],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
        }


def test_openai_tool_calls_are_forwarded_with_finish_reason():
    runtime = ToolRuntime()
    client = client_for(runtime)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": [{"role": "user", "content": "weather?"}],
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object"}},
                }
            ],
        },
    )
    body = response.text
    assert '"tool_calls"' in body
    assert '"name": "get_weather"' in body
    assert '"finish_reason": "tool_calls"' in body
    assert runtime.payloads[0]["tools"][0]["function"]["name"] == "get_weather"


def test_anthropic_tool_use_is_returned_as_content_blocks():
    client = client_for(ToolRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {"type": "object"},
                }
            ],
        },
    )
    body = response.json()
    assert body["stop_reason"] == "tool_use"
    block = body["content"][0]
    assert block["type"] == "tool_use"
    assert block["name"] == "get_weather"
    assert block["input"] == {"city": "Paris"}


def test_anthropic_stream_emits_tool_use_blocks():
    client = client_for(ToolRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "stream": True,
        },
    )
    events = parse_sse(response.text)
    starts = [
        payload
        for kind, payload in events
        if kind == "content_block_start"
        and payload["content_block"]["type"] == "tool_use"
    ]
    assert starts and starts[0]["content_block"]["name"] == "get_weather"
    deltas = [
        payload
        for kind, payload in events
        if kind == "content_block_delta"
        and payload["delta"]["type"] == "input_json_delta"
    ]
    assert deltas and "Paris" in deltas[0]["delta"]["partial_json"]
    stop = [payload for kind, payload in events if kind == "message_delta"][0]
    assert stop["delta"]["stop_reason"] == "tool_use"


def test_anthropic_tool_result_messages_are_translated_to_tool_role():
    runtime = ToolRuntime()
    client = client_for(runtime)
    client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}
                    ],
                },
            ],
            "stream": True,
        },
    )
    messages = runtime.payloads[0]["messages"]
    assert messages[1]["tool_calls"][0]["id"] == "call_1"
    assert messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
