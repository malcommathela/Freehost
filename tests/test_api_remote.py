import json
from typing import Any, AsyncIterator

from fastapi.testclient import TestClient

from freehost.api import create_app, estimate_tokens
from freehost.config import Settings
from freehost.errors import RuntimeUnavailable


TEST_API_KEY = "example-api-key-0123456789abcdef"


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
    assert response.json()["input_tokens"] >= 2


def test_count_tokens_includes_tools_and_tool_results():
    client = client_for(FakeRuntime())
    base = {"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]}
    plain = client.post("/v1/messages/count_tokens", json=base).json()["input_tokens"]
    with_tools = client.post(
        "/v1/messages/count_tokens",
        json={
            **base,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "x" * 200,
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
        },
    ).json()["input_tokens"]
    with_result = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-test",
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "y" * 200}]}
            ],
        },
    ).json()["input_tokens"]
    assert with_tools > plain
    assert with_result > plain


def budget_client(context_tokens):
    settings = Settings(
        runtime="colab",
        model="remote/model",
        model_id="freehost-test",
        context_tokens=context_tokens,
        output_tokens=10,
    )
    return TestClient(create_app(settings, runtime=FakeRuntime()))


def test_context_budget_exact_fit_passes_and_one_over_rejects():
    messages = [{"role": "user", "content": "hi"}]
    estimate = estimate_tokens(messages)
    ok = budget_client(estimate + 10).post(
        "/v1/chat/completions",
        json={"model": "freehost-test", "messages": messages, "max_tokens": 10},
    )
    assert ok.status_code == 200
    over = budget_client(estimate + 9).post(
        "/v1/chat/completions",
        json={"model": "freehost-test", "messages": messages, "max_tokens": 10},
    )
    assert over.status_code == 400
    assert "context budget" in over.json()["detail"]


def test_context_budget_includes_tool_schemas():
    messages = [{"role": "user", "content": "hi"}]
    estimate = estimate_tokens(messages)
    client = budget_client(estimate + 10)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": messages,
            "max_tokens": 10,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "big", "description": "x" * 400},
                }
            ],
        },
    )
    assert response.status_code == 400


def test_context_budget_rejects_oversized_anthropic_request():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "x" * 160000}],
        },
    )
    assert response.status_code == 400
    assert "context budget" in response.json()["detail"]


def test_context_budget_includes_anthropic_tool_results():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "c1",
                            "content": "y" * 160000,
                        }
                    ],
                },
            ],
        },
    )
    assert response.status_code == 400


def test_oversized_output_budget_is_capped_not_rejected():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 999999,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status_code == 200


def test_zero_output_budget_rejected():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 0,
        },
    )
    assert response.status_code == 400


def test_image_content_is_rejected_not_dropped():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                    ],
                }
            ],
        },
    )
    assert response.status_code == 400
    assert "text only" in response.json()["detail"]


def test_anthropic_image_content_is_rejected():
    client = client_for(FakeRuntime())
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "xx"}}]}
            ],
        },
    )
    assert response.status_code == 400


class LengthRuntime(FakeRuntime):
    async def complete_chat(self, payload):
        result = await super().complete_chat(payload)
        result["choices"][0]["finish_reason"] = "length"
        return result

    async def stream_chat(self, payload):
        async for item in super().stream_chat(payload):
            yield item


def test_anthropic_max_tokens_stop_reason():
    client = client_for(LengthRuntime())
    response = client.post(
        "/v1/messages",
        json={"model": "claude-test", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["stop_reason"] == "max_tokens"


def test_anthropic_tool_choice_forwarded_and_validated():
    runtime = ToolRuntime()
    client = client_for(runtime)
    tools = [{"name": "get_weather", "input_schema": {"type": "object"}}]
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": tools,
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert runtime.payloads[0]["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}

    client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": tools,
            "tool_choice": {"type": "none"},
            "stream": True,
        },
    )
    assert runtime.payloads[-1]["tool_choice"] == "none"

    bad = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": tools,
            "tool_choice": {"type": "sometimes"},
        },
    )
    assert bad.status_code == 400


def test_manager_readiness_failure_maps_to_503():
    class FailingManager:
        status = "error"
        error = "colab login required"
        recovery_error = None
        state = {}

        async def ensure_ready(self):
            raise RuntimeUnavailable("colab login required")

    settings = Settings(runtime="colab", model="remote/model", model_id="freehost-test")
    client = TestClient(create_app(settings, manager=FailingManager()))
    response = client.post(
        "/v1/chat/completions",
        json={"model": "freehost-test", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 503
    assert "colab login required" in response.json()["detail"]


def test_health_performs_real_readiness_probe():
    from freehost.orchestrator import RuntimeManager
    from freehost.errors import TunnelError

    class Probe:
        recovering = False

        async def probe(self, timeout=3.0):
            raise TunnelError("remote unreachable")

    settings = Settings(runtime="colab", model="remote/model", model_id="freehost-test")
    manager = RuntimeManager(settings)
    manager.orchestrator = Probe()
    manager.runtime = object()
    manager.status = "ready"
    client = TestClient(create_app(settings, manager=manager))
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["ready"] is False
    assert "remote unreachable" in body["recovery_error"]


def keyed_client():
    settings = Settings(
        runtime="colab",
        model="remote/model",
        model_id="freehost-test",
        api_key=TEST_API_KEY,
    )
    return TestClient(create_app(settings, runtime=FakeRuntime()))


def test_api_key_required_when_configured():
    client = keyed_client()
    payload = {"model": "freehost-test", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", json=payload).status_code == 401
    wrong = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"Authorization": "Bearer wrong"},
    )
    assert wrong.status_code == 401
    assert TEST_API_KEY not in wrong.text
    ok = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {TEST_API_KEY}"},
    )
    assert ok.status_code == 200
    assert client.get("/v1/models").status_code == 401
    assert client.get("/health").status_code == 200


def test_api_key_accepts_x_api_key_for_anthropic():
    client = keyed_client()
    payload = {
        "model": "claude-test",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert client.post("/v1/messages", json=payload).status_code == 401
    ok = client.post(
        "/v1/messages",
        json=payload,
        headers={"x-api-key": TEST_API_KEY},
    )
    assert ok.status_code == 200


def test_models_advertise_text_only_and_limits():
    client = client_for(FakeRuntime())
    data = client.get("/v1/models").json()["data"][0]
    assert data["capabilities"]["input"] == ["text"]
    assert data["context_length"] == 32768
    assert data["max_output_tokens"] == 2048


def test_max_completion_tokens_is_forwarded():
    runtime = ToolRuntime()
    client = client_for(runtime)
    client.post(
        "/v1/chat/completions",
        json={
            "model": "freehost-test",
            "messages": [{"role": "user", "content": "weather?"}],
            "max_completion_tokens": 123,
            "stream": True,
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        },
    )
    assert runtime.payloads[0]["max_completion_tokens"] == 123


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


def test_requests_wait_for_provisioning_on_both_protocols():
    import asyncio
    import threading

    from freehost.orchestrator import Deployment, RuntimeManager

    gate = threading.Event()
    runtime = FakeRuntime()

    class GatedOrchestrator:
        starts = 0

        async def start(self):
            type(self).starts += 1
            await asyncio.to_thread(gate.wait, 10)

            class Session:
                name = "freehost"

            class Hardware:
                def as_dict(self):
                    return {}

            return Deployment(session=Session(), hardware=Hardware(), tunnel=None, remote=runtime)

        async def ensure_ready(self):
            return None

        async def stop(self):
            pass

    settings = Settings(runtime="colab", model="remote/model", model_id="freehost-test")
    manager = RuntimeManager(settings)
    manager.orchestrator = GatedOrchestrator()
    client = TestClient(create_app(settings, manager=manager))
    timer = threading.Timer(0.4, gate.set)
    with client:
        timer.start()
        chat = client.post(
            "/v1/chat/completions",
            json={"model": "freehost-test", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert chat.status_code == 200
        assert chat.json()["choices"][0]["message"]["content"] == "Hello from FreeHost"
        messages = client.post(
            "/v1/messages",
            json={"model": "claude-test", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert messages.status_code == 200
        assert messages.json()["content"][0]["text"] == "Hello from FreeHost"
    assert GatedOrchestrator.starts == 1


class LosingRuntime(FakeRuntime):
    def __init__(self) -> None:
        super().__init__()
        self.stream_calls = 0
        self.complete_calls = 0

    async def stream_chat(self, payload):
        self.stream_calls += 1
        yield {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "model": "remote/model",
            "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
        }
        from freehost.errors import TunnelError

        raise TunnelError("ssh tunnel lost")

    async def complete_chat(self, payload):
        self.complete_calls += 1
        from freehost.errors import TunnelError

        raise TunnelError("ssh tunnel lost")


def test_openai_runtime_loss_mid_stream_is_interrupted_not_replayed():
    runtime = LosingRuntime()
    client = client_for(runtime)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "freehost-test", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.status_code == 200
    body = response.text
    assert '"content": "Hello"' in body
    assert "interrupted before completion" in body
    assert "not replayed" in body
    assert "retry the request" in body
    assert '"finish_reason": "stop"' not in body
    assert "data: [DONE]" in body
    assert runtime.stream_calls == 1


def test_anthropic_runtime_loss_mid_stream_sends_error_without_completion():
    runtime = LosingRuntime()
    client = client_for(runtime)
    response = client.post(
        "/v1/messages",
        json={"model": "claude-test", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    kinds = [kind for kind, _ in events]
    assert "error" in kinds
    assert "message_stop" not in kinds
    error = [payload for kind, payload in events if kind == "error"][0]
    assert "interrupted before completion" in error["error"]["message"]
    assert runtime.stream_calls == 1


def test_runtime_loss_non_streaming_both_protocols_is_actionable_502():
    runtime = LosingRuntime()
    client = client_for(runtime)
    openai = client.post(
        "/v1/chat/completions",
        json={"model": "freehost-test", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert openai.status_code == 502
    assert "not replayed" in openai.json()["detail"]
    anthropic = client.post(
        "/v1/messages",
        json={"model": "claude-test", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert anthropic.status_code == 502
    assert "retry the request" in anthropic.json()["detail"]
    assert runtime.complete_calls == 2


def test_stream_cancellation_does_not_block_other_requests():
    import asyncio

    import httpx

    class SlowRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.closed = False

        async def stream_chat(self, payload):
            try:
                yield {
                    "id": "chatcmpl-slow",
                    "object": "chat.completion.chunk",
                    "model": "remote/model",
                    "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
                }
                self.started.set()
                await self.release.wait()
                yield {
                    "id": "chatcmpl-slow",
                    "object": "chat.completion.chunk",
                    "model": "remote/model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            finally:
                self.closed = True

    async def scenario():
        runtime = SlowRuntime()
        settings = Settings(runtime="colab", model="remote/model", model_id="freehost-test")
        app = create_app(settings, runtime=runtime)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async def first():
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": "freehost-test", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                ) as response:
                    assert response.status_code == 200
                    async for _line in response.aiter_lines():
                        pass

            task = asyncio.create_task(first())
            await asyncio.wait_for(runtime.started.wait(), 5)
            other = await client.post(
                "/v1/chat/completions",
                json={"model": "freehost-test", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert other.status_code == 200
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            runtime.release.set()
            await asyncio.sleep(0.1)
            assert runtime.closed

    asyncio.run(scenario())
