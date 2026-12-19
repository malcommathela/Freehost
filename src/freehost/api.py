from __future__ import annotations

from contextlib import asynccontextmanager
import hmac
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
    InvalidRequest,
    RemoteInferenceError,
    RuntimeUnavailable,
    TunnelError,
    UnsupportedContent,
    redact_secret,
)
from .orchestrator import RuntimeManager
from .runtime import MockRuntime, Runtime

log = logging.getLogger("freehost")

TEXT_PART_TYPES = {"text", "input_text", "tool_use"}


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
    max_completion_tokens: int | None = None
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
    tool_choice: Any = None


def ensure_text_only(content: Any) -> None:
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "tool_result":
                ensure_text_only(part.get("content"))
                continue
            if kind in TEXT_PART_TYPES or kind is None:
                continue
            raise UnsupportedContent(
                f"content type '{kind}' is not supported: FreeHost models are text only"
            )
    elif isinstance(content, dict):
        kind = content.get("type")
        if kind is not None and kind not in TEXT_PART_TYPES:
            raise UnsupportedContent(
                f"content type '{kind}' is not supported: FreeHost models are text only"
            )


def openai_tool_choice(choice: Any) -> Any:
    if choice is None:
        return None
    if not isinstance(choice, dict):
        raise InvalidRequest("tool_choice must be an object")
    kind = choice.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool":
        name = choice.get("name")
        if not isinstance(name, str) or not name:
            raise InvalidRequest("tool_choice of type 'tool' requires a name")
        return {"type": "function", "function": {"name": name}}
    raise InvalidRequest(f"unsupported tool_choice type: {kind}")


def anthropic_stop(
    finish: str | None, has_tool_calls: bool, stop_sequence: str | None
) -> tuple[str, str | None]:
    if has_tool_calls:
        return "tool_use", None
    if finish == "length":
        return "max_tokens", None
    if finish == "stop_sequence" or stop_sequence:
        return "stop_sequence", stop_sequence
    return "end_turn", None


def flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content["text"] if isinstance(content.get("text"), str) else ""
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
        ensure_text_only(content)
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


def estimate_tokens(messages: list[dict[str, Any]], tools: Any = None) -> int:
    serialized = json.dumps(
        {"messages": messages, "tools": tools or []}, ensure_ascii=False
    )
    return max(1, len(serialized) // 4 + 4 * len(messages))


DEFAULT_OUTPUT_BUDGET = 512


def enforce_context_budget(
    settings: Settings,
    messages: list[dict[str, Any]],
    tools: Any,
    requested_output: int | None,
) -> int:
    if requested_output is not None and requested_output < 1:
        raise InvalidRequest("output token budget must be at least 1")
    effective_output = min(
        requested_output or DEFAULT_OUTPUT_BUDGET, settings.output_tokens
    )
    estimated_input = estimate_tokens(messages, tools)
    if estimated_input + effective_output > settings.context_tokens:
        raise InvalidRequest(
            f"estimated input of {estimated_input} tokens plus {effective_output} output "
            f"tokens exceeds the {settings.context_tokens}-token context budget; "
            "shorten the conversation or reduce tool schemas"
        )
    return effective_output


def sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def sse_data(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _interruption_message(exc: FreeHostError) -> str:
    return (
        redact_secret(str(exc))
        + " The generation was interrupted before completion and was not replayed; "
        "retry the request."
    )


def _http_error(exc: FreeHostError) -> HTTPException:
    detail = redact_secret(str(exc))
    if isinstance(exc, (UnsupportedContent, InvalidRequest)):
        return HTTPException(status_code=400, detail=detail)
    if isinstance(exc, RemoteInferenceError) and exc.status_code in (400, 404, 422):
        return HTTPException(status_code=exc.status_code, detail=detail)
    if isinstance(exc, (RuntimeUnavailable, ColabAuthRequired, ColabNotInstalled, ColabQuotaExceeded)):
        return HTTPException(status_code=503, detail=detail)
    if isinstance(exc, TunnelError):
        return HTTPException(status_code=502, detail=_interruption_message(exc))
    if isinstance(exc, RemoteInferenceError) and (exc.status_code is None or exc.status_code >= 500):
        return HTTPException(status_code=502, detail=_interruption_message(exc))
    return HTTPException(status_code=502, detail=detail)


def create_app(
    settings: Settings | None = None,
    runtime: Runtime | None = None,
    manager: RuntimeManager | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    mock = runtime or (MockRuntime() if settings.runtime == "mock" else None)
    if manager is None and mock is None:
        manager = RuntimeManager(settings)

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
            snapshot = await manager.readiness()
            return {
                "runtime": "colab",
                "model": settings.model_id,
                "session": settings.colab_session,
                "context_tokens": settings.context_tokens,
                "output_tokens": settings.output_tokens,
                **snapshot,
            }
        return {"status": "ok", "ready": True, "runtime": "mock", "model": mock.name if mock else None}

    def require_api_key(request: Request) -> None:
        if not settings.api_key:
            return
        presented = ""
        authorization = request.headers.get("authorization", "")
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value:
            presented = value
        else:
            presented = request.headers.get("x-api-key", "")
        if not presented or not hmac.compare_digest(presented, settings.api_key):
            raise HTTPException(
                status_code=401,
                detail="invalid or missing FreeHost API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/v1/models")
    async def models(request: Request) -> dict[str, Any]:
        require_api_key(request)
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id(),
                    "object": "model",
                    "owned_by": "freehost",
                    "hf_model": settings.model,
                    "context_length": settings.context_tokens,
                    "max_output_tokens": settings.output_tokens,
                    "capabilities": {"input": ["text"], "output": ["text"], "tools": True},
                }
            ],
        }

    def build_chat_payload(request: ChatRequest) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        messages = []
        for message in request.messages:
            ensure_text_only(message.content)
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
        enforce_context_budget(
            settings,
            messages,
            payload.get("tools"),
            payload.get("max_completion_tokens") or payload.get("max_tokens"),
        )
        if manager is not None:
            payload["model"] = settings.model
        return payload

    async def runtime_or_http_error() -> Runtime:
        try:
            return await active_runtime()
        except FreeHostError as exc:
            raise _http_error(exc) from exc

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatRequest, http_request: Request):
        require_api_key(http_request)
        requested = request.model or model_id()
        if requested not in allowed_models():
            raise HTTPException(status_code=404, detail=f"Unknown model: {requested}")

        try:
            r = await runtime_or_http_error()
        except HTTPException:
            raise
        try:
            payload = build_chat_payload(request)
        except FreeHostError as exc:
            raise _http_error(exc) from exc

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
                    log.warning("stream failed: %s", redact_secret(str(exc)))
                    yield sse_data(
                        {"error": {"message": _interruption_message(exc), "type": "freehost_error"}}
                    )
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
        require_api_key(http_request)
        try:
            r = await runtime_or_http_error()
            ensure_text_only(request.system)
            messages = anthropic_messages_to_openai(request.messages, request.system)
            choice = openai_tool_choice(request.tool_choice)
            tools = openai_tools_from_anthropic(request.tools)
            effective_output = enforce_context_budget(
                settings, messages, tools, request.max_tokens
            )
        except FreeHostError as exc:
            raise _http_error(exc) from exc
        payload: dict[str, Any] = {
            "model": settings.model if manager is not None else model_id(),
            "messages": messages,
            "max_tokens": effective_output,
            "stream": request.stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop_sequences:
            payload["stop"] = request.stop_sequences
        if tools:
            payload["tools"] = tools
            if choice is not None:
                payload["tool_choice"] = choice

        message_id = f"msg_{uuid.uuid4().hex}"
        if not request.stream:
            try:
                result = await r.complete_chat(payload)
            except FreeHostError as exc:
                raise _http_error(exc) from exc
            answer = result["choices"][0]
            blocks = anthropic_tool_blocks(answer["message"])
            usage = result.get("usage", {})
            stop_reason, stop_sequence = anthropic_stop(
                answer.get("finish_reason"),
                any(block["type"] == "tool_use" for block in blocks),
                (result.get("freehost") or {}).get("stop_sequence"),
            )
            return {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model_id(),
                "content": blocks or [{"type": "text", "text": ""}],
                "stop_reason": stop_reason,
                "stop_sequence": stop_sequence,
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
            finish_reason: str | None = None
            matched_stop: str | None = None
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
                    if item.get("freehost"):
                        matched_stop = item["freehost"].get("stop_sequence")
                    item_choice = (item.get("choices") or [{}])[0]
                    if item_choice.get("finish_reason"):
                        finish_reason = item_choice["finish_reason"]
            except FreeHostError as exc:
                yield sse_event(
                    "error",
                    {
                        "type": "error",
                        "error": {"type": "api_error", "message": _interruption_message(exc)},
                    },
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
            stop_reason, stop_sequence = anthropic_stop(
                finish_reason, bool(tool_calls), matched_stop
            )
            yield sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": stop_sequence,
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
    async def count_tokens(request: AnthropicRequest, http_request: Request) -> dict[str, int]:
        require_api_key(http_request)
        try:
            ensure_text_only(request.system)
            messages = anthropic_messages_to_openai(request.messages, request.system)
        except FreeHostError as exc:
            raise _http_error(exc) from exc
        tools = openai_tools_from_anthropic(request.tools)
        return {"input_tokens": estimate_tokens(messages, tools)}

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
