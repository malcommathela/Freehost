from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .errors import (
    ColabAuthRequired,
    ColabNotInstalled,
    ColabQuotaExceeded,
    FreeHostError,
    RemoteInferenceError,
    RuntimeUnavailable,
    TunnelError,
)
from .orchestrator import RuntimeManager
from .runtime import MockRuntime, Runtime

log = logging.getLogger("freehost")


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None
    tool_calls: Any = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stop: Any = None


class AnthropicMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None


class AnthropicRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[AnthropicMessage] = Field(min_length=1)
    system: Any = None
    max_tokens: int = 1024
    temperature: float | None = None
    top_p: float | None = None
    stop_sequences: list[str] | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None


def flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


def openai_tools_from_anthropic(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            continue
        function: dict[str, Any] = {"name": tool["name"]}
        if isinstance(tool.get("description"), str):
            function["description"] = tool["description"]
        if isinstance(tool.get("input_schema"), dict):
            function["parameters"] = tool["input_schema"]
        converted.append({"type": "function", "function": function})
    return converted


def anthropic_messages_to_openai(
    messages: list["AnthropicMessage"], system: Any
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    system_text = flatten_content(system)
    if system_text:
        converted.append({"role": "system", "content": system_text})
    for message in messages:
        content = message.content
        if isinstance(content, str) or content is None:
            converted.append(
                {"role": message.role, "content": flatten_content(content)}
            )
            continue
        if not isinstance(content, list):
            converted.append({"role": message.role, "content": ""})
            continue
        texts = [
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if message.role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(texts),
            }
            calls = [
                {
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
                for block in content
                if isinstance(block, dict) and block.get("type") == "tool_use"
            ]
            if calls:
                entry["tool_calls"] = calls
            converted.append(entry)
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id"),
                        "content": flatten_content(block.get("content")),
                    }
                )
        if texts:
            converted.append({"role": "user", "content": "\n".join(texts)})
    return converted


def anthropic_tool_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    text = message.get("content")
    if isinstance(text, str) and text:
        blocks.append({"type": "text", "text": text})
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            arguments = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id"),
                "name": function.get("name"),
                "input": arguments if isinstance(arguments, dict) else {},
            }
        )
    return blocks


def sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def sse_data(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _http_error(exc: FreeHostError) -> HTTPException:
    if isinstance(exc, RemoteInferenceError) and exc.status_code in (400, 404, 422):
        return HTTPException(status_code=exc.status_code, detail=str(exc))
    if isinstance(exc, (RuntimeUnavailable, ColabAuthRequired, ColabNotInstalled, ColabQuotaExceeded)):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, TunnelError):
        return HTTPException(status_code=502, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


def create_app(
    settings: Settings | None = None,
    runtime: Runtime | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    mock = runtime or (MockRuntime() if settings.runtime == "mock" else None)
    manager = RuntimeManager(settings) if mock is None else None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if manager is not None:
            manager.start_background()
        try:
            yield
        finally:
            if manager is not None:
                await manager.close()
            elif mock is not None and hasattr(mock, "close"):
                await mock.close()

    app = FastAPI(title="FreeHost", version="0.2.0", lifespan=lifespan)

    async def active_runtime() -> Runtime:
        if manager is not None:
            return await manager.ensure_ready()
        assert mock is not None
        return mock

    def model_id() -> str:
        return settings.model_id if manager is not None else (mock.name if mock else settings.model_id)

    def allowed_models() -> set[str]:
        if manager is not None:
            return {settings.model_id, settings.model}
        return {mock.name} if mock is not None else set()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        if manager is not None:
            return {
                "status": manager.status,
                "runtime": "colab",
                "model": settings.model_id,
                "session": settings.colab_session,
                "error": manager.error,
                **manager.state,
            }
        return {"status": "ok", "runtime": "mock", "model": mock.name if mock else None}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id(),
                    "object": "model",
                    "owned_by": "freehost",
                }
            ],
        }

    def build_chat_payload(request: ChatRequest) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        messages = []
        for message in request.messages:
            entry: dict[str, Any] = {
                "role": message.role,
                "content": flatten_content(message.content),
            }
            if message.tool_calls:
                entry["tool_calls"] = message.tool_calls
            if message.tool_call_id:
                entry["tool_call_id"] = message.tool_call_id
            messages.append(entry)
        payload["messages"] = messages
        if manager is not None:
            payload["model"] = settings.model
        return payload

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatRequest, http_request: Request):
        requested = request.model or model_id()
        if requested not in allowed_models():
            raise HTTPException(status_code=404, detail=f"Unknown model: {requested}")

        r = await active_runtime()
        payload = build_chat_payload(request)

        if request.stream:
            stream = r.stream_chat(payload)
            try:
                first = await stream.__anext__()
            except StopAsyncIteration as exc:
                raise HTTPException(status_code=502, detail="remote returned an empty stream") from exc
            except FreeHostError as exc:
                raise _http_error(exc) from exc

            async def events() -> AsyncIterator[str]:
                try:
                    yield sse_data(_rewrite(first, model_id()))
                    async for item in stream:
                        if await http_request.is_disconnected():
                            break
                        yield sse_data(_rewrite(item, model_id()))
                except FreeHostError as exc:
                    log.warning("stream failed: %s", exc)
                    yield sse_data({"error": {"message": str(exc), "type": "freehost_error"}})
                finally:
                    await stream.aclose()
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            result = await r.complete_chat(payload)
        except FreeHostError as exc:
            raise _http_error(exc) from exc
        return _rewrite(result, model_id())

    @app.post("/v1/messages")
    async def anthropic_messages(request: AnthropicRequest, http_request: Request):
        r = await active_runtime()
        messages = anthropic_messages_to_openai(request.messages, request.system)
        payload: dict[str, Any] = {
            "model": settings.model if manager is not None else model_id(),
            "messages": messages,
            "max_tokens": request.max_tokens,
            "stream": request.stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop_sequences:
            payload["stop"] = request.stop_sequences
        tools = openai_tools_from_anthropic(request.tools)
        if tools:
            payload["tools"] = tools

        message_id = f"msg_{uuid.uuid4().hex}"
        if not request.stream:
            try:
                result = await r.complete_chat(payload)
            except FreeHostError as exc:
                raise _http_error(exc) from exc
            choice = result["choices"][0]
            blocks = anthropic_tool_blocks(choice["message"])
            usage = result.get("usage", {})
            return {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model_id(),
                "content": blocks or [{"type": "text", "text": ""}],
                "stop_reason": (
                    "tool_use"
                    if any(block["type"] == "tool_use" for block in blocks)
                    else "end_turn"
                ),
                "stop_sequence": None,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                },
            }

        stream = r.stream_chat(payload)
        try:
            first = await stream.__anext__()
        except StopAsyncIteration as exc:
            raise HTTPException(status_code=502, detail="remote returned an empty stream") from exc
        except FreeHostError as exc:
            raise _http_error(exc) from exc

        async def events() -> AsyncIterator[str]:
            output_tokens = 0
            tool_calls: list[dict[str, Any]] = []
            yield sse_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model_id(),
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                },
            )
            yield sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            try:
                async for item in _chain(first, stream):
                    if await http_request.is_disconnected():
                        break
                    delta = (item.get("choices") or [{}])[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        yield sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": text},
                            },
                        )
                    for call in delta.get("tool_calls") or []:
                        tool_calls.append(call)
                    usage = item.get("usage")
                    if usage:
                        output_tokens = usage.get("completion_tokens", output_tokens)
            except FreeHostError as exc:
                yield sse_event(
                    "error",
                    {"type": "error", "error": {"type": "api_error", "message": str(exc)}},
                )
                return
            finally:
                await stream.aclose()
            yield sse_event(
                "content_block_stop", {"type": "content_block_stop", "index": 0}
            )
            for position, call in enumerate(tool_calls, start=1):
                function = call.get("function") or {}
                yield sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": position,
                        "content_block": {
                            "type": "tool_use",
                            "id": call.get("id"),
                            "name": function.get("name"),
                            "input": {},
                        },
                    },
                )
                yield sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": position,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": function.get("arguments") or "{}",
                        },
                    },
                )
                yield sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": position},
                )
            yield sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": "tool_use" if tool_calls else "end_turn",
                        "stop_sequence": None,
                    },
                    "usage": {"output_tokens": output_tokens},
                },
            )
            yield sse_event("message_stop", {"type": "message_stop"})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: AnthropicRequest) -> dict[str, int]:
        text = flatten_content(request.system)
        for message in request.messages:
            text += flatten_content(message.content)
        return {"input_tokens": max(1, len(text) // 4)}

    return app


async def _chain(
    first: dict[str, Any], rest: AsyncIterator[dict[str, Any]]
) -> AsyncIterator[dict[str, Any]]:
    yield first
    async for item in rest:
        yield item


def _rewrite(payload: dict[str, Any], model: str) -> dict[str, Any]:
    rewritten = dict(payload)
    rewritten["model"] = model
    return rewritten


app = create_app()
