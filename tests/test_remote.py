import asyncio
import json

import httpx
import pytest

from freehost.remote import RemoteInference, iter_sse


TEST_TOKEN = "example-token-0123456789abcdef"
TEST_TOKEN_VALUE = "example-token-value-0123456789abcdef"


def run(coro):
    return asyncio.run(coro)


def test_client_ignores_environment_proxy_settings():
    remote = RemoteInference(
        base_url="http://127.0.0.1:18080",
        token=TEST_TOKEN,
        model="remote/model",
        model_id="public-model",
    )
    assert remote._client._trust_env is False


def test_iter_sse_parses_events():
    async def scenario():
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"a": 1}\n\ndata: {"b": 2}\n\ndata: [DONE]\n\n',
            )
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            async with client.stream("GET", "/") as response:
                return [item async for item in iter_sse(response)]

    assert run(scenario()) == [{"a": 1}, {"b": 2}]


def test_stream_chat_sends_bearer_and_parses_chunks():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["authorization"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                b'data: [DONE]\n\n'
            ),
        )

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            remote = RemoteInference(
                base_url="http://test",
                token=TEST_TOKEN,
                model="remote/model",
                model_id="public-model",
                client=client,
            )
            return [chunk async for chunk in remote.stream_chat({"messages": []})]

    chunks = run(scenario())
    assert chunks[0]["choices"][0]["delta"]["content"] == "hello"
    assert seen["authorization"] == f"Bearer {TEST_TOKEN}"
    assert seen["body"]["stream"] is True


def test_remote_error_is_mapped_without_echoing_token():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "invalid inference token"})

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test"
        ) as client:
            remote = RemoteInference(
                base_url="http://test",
                token=TEST_TOKEN,
                model="remote/model",
                model_id="public-model",
                client=client,
            )
            return await remote.health()

    with pytest.raises(Exception) as raised:
        run(scenario())
    assert "rejected the bearer token" in str(raised.value)
    assert TEST_TOKEN not in str(raised.value)


def test_remote_error_detail_redacts_token_and_hf_token():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={"detail": f"boom {TEST_TOKEN_VALUE} hf_AbCdEfGh12345678"},
        )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test"
        ) as client:
            remote = RemoteInference(
                base_url="http://test",
                token=TEST_TOKEN_VALUE,
                model="remote/model",
                model_id="public-model",
                client=client,
            )
            return await remote.complete_chat({"messages": []})

    with pytest.raises(Exception) as raised:
        run(scenario())
    assert TEST_TOKEN_VALUE not in str(raised.value)
    assert "hf_AbCdEfGh12345678" not in str(raised.value)
    assert "<redacted>" in str(raised.value)


class RecordingStream(httpx.AsyncByteStream):
    def __init__(self):
        self.closed = False

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
        await asyncio.sleep(30)

    async def aclose(self):
        self.closed = True


def test_closing_the_stream_cancels_the_upstream_response():
    stream = RecordingStream()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test"
        ) as client:
            remote = RemoteInference(
                base_url="http://test",
                token="token",
                model="remote/model",
                model_id="public-model",
                client=client,
            )
            chunks = remote.stream_chat({"messages": []})
            assert (await chunks.__anext__())["choices"][0]["delta"]["content"] == "first"
            await chunks.aclose()

    run(scenario())
    assert stream.closed
