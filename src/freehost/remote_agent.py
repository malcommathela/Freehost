#!/usr/bin/env python3
"""FreeHost remote inference agent.

Runs inside the Colab runtime, bound to loopback, and is only reachable through
the SSH port forward managed by FreeHost. Authentication is a separate bearer
token minted by FreeHost; Colab OAuth never grants access to this endpoint.

This file is uploaded and executed on the remote runtime. It is intentionally
standalone and does not import the local `freehost` package.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import queue
import sys
import threading
import time
import uuid
from typing import Any

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

MODEL = os.getenv("FREEHOST_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
TOKEN = os.getenv("FREEHOST_INFERENCE_TOKEN", "")
ENGINE = "transformers"
MAX_INPUT_TOKENS = int(os.getenv("FREEHOST_MAX_INPUT_TOKENS", "32768"))
MAX_OUTPUT_TOKENS = int(os.getenv("FREEHOST_MAX_OUTPUT_TOKENS", "2048"))
DEFAULT_MAX_NEW_TOKENS = 512

STATE: dict[str, Any] = {
    "status": "loading",
    "model": MODEL,
    "engine": ENGINE,
    "started_at": time.time(),
    "loaded_at": None,
    "model_load_s": None,
    "device": None,
    "gpu": None,
    "vram_total_mb": None,
    "vram_used_mb": None,
    "python": sys.version.split()[0],
    "error": None,
    "last": None,
}
_MODEL: Any = None
_TOKENIZER: Any = None
_LOAD_LOCK = threading.Lock()


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None
    tool_calls: Any = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stop: Any = None


def ensure_text_only(content: Any) -> None:
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "tool_result":
                ensure_text_only(part.get("content"))
                continue
            if kind in {"text", "input_text", "tool_use"} or kind is None:
                continue
            raise ValueError(
                f"content type '{kind}' is not supported: FreeHost models are text only"
            )
    elif isinstance(content, dict):
        kind = content.get("type")
        if kind is not None and kind not in {"text", "input_text", "tool_use"}:
            raise ValueError(
                f"content type '{kind}' is not supported: FreeHost models are text only"
            )


def stop_sequences(value: Any) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = [item for item in value if isinstance(item, str)]
    else:
        items = []
    return [item for item in items if item][:4]


def tool_policy(request: ChatRequest) -> tuple[list[dict[str, Any]], str, str | None]:
    tools = list(request.tools or [])
    choice = request.tool_choice
    if not tools:
        return [], "none", None
    if choice is None:
        return tools, "auto", None
    if isinstance(choice, str):
        if choice == "none":
            return [], "none", None
        if choice in {"auto", "required"}:
            return tools, choice, None
        raise ValueError(f"unsupported tool_choice: {choice}")
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind == "function":
            name = (choice.get("function") or {}).get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("tool_choice function selection requires a name")
            selected = [
                tool
                for tool in tools
                if (tool.get("function") or {}).get("name") == name
            ]
            if not selected:
                raise ValueError(f"tool_choice names an unknown tool: {name}")
            return selected, "named", name
        if kind == "none":
            return [], "none", None
        if kind in {"auto", "required"}:
            return tools, kind, None
    raise ValueError("unsupported tool_choice")


def check_context_budget(prompt_tokens: int, max_new_tokens: int, budget: int) -> None:
    if prompt_tokens + max_new_tokens > budget:
        raise ValueError(
            f"input of {prompt_tokens} tokens plus {max_new_tokens} output tokens "
            f"exceeds the {budget}-token context budget; request rejected, not truncated"
        )


def output_token_budget(request: ChatRequest) -> int:
    requested = request.max_completion_tokens or request.max_tokens
    return min(max(int(requested or DEFAULT_MAX_NEW_TOKENS), 1), MAX_OUTPUT_TOKENS)


def apply_tool_policy(
    calls: list[dict[str, Any]], mode: str, named: str | None
) -> list[dict[str, Any]]:
    if mode == "none":
        return []
    if mode == "named":
        return [
            call
            for call in calls
            if (call.get("function") or {}).get("name") == named
        ]
    return calls


def template_messages(request: ChatRequest) -> list[dict[str, Any]]:
    messages = []
    for message in request.messages:
        entry: dict[str, Any] = {
            "role": message.role,
            "content": flatten_content(message.content),
        }
        if message.tool_calls:
            entry["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **(call.get("function") or {}),
                        "arguments": _arguments_object(
                            (call.get("function") or {}).get("arguments")
                        ),
                    },
                }
                for call in message.tool_calls
            ]
        if message.tool_call_id:
            entry["tool_call_id"] = message.tool_call_id
        messages.append(entry)
    return messages


def _arguments_object(value: Any) -> Any:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        return decoded if isinstance(decoded, dict) else value
    return value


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


TOOL_MARKER = "<tool_call>"
TOOL_END = "</tool_call>"


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    remaining = text
    while TOOL_MARKER in remaining:
        before, _, rest = remaining.partition(TOOL_MARKER)
        body, closed, after = rest.partition(TOOL_END)
        if not closed:
            break
        remaining = before + after
        try:
            data = json.loads(body.strip())
        except ValueError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            continue
        arguments = data.get("arguments", {})
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": data["name"],
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    return remaining.strip(), calls


def hold_back(buffer: str, tokens: list[str]) -> tuple[str, str]:
    keep = 0
    for token in tokens:
        limit = min(len(buffer), len(token) - 1)
        for size in range(limit, keep, -1):
            if buffer.endswith(token[:size]):
                keep = size
                break
    return buffer[: len(buffer) - keep], buffer[len(buffer) - keep :]


def earliest_stop(buffer: str, stops: list[str]) -> tuple[int, str] | None:
    best: tuple[int, str] | None = None
    for stop in stops:
        index = buffer.find(stop)
        if index != -1 and (best is None or index < best[0]):
            best = (index, stop)
    return best


def parse_fenced_tool_call(segment: str, allowed_names: set[str]) -> dict[str, Any] | None:
    text = segment.strip()
    if text.startswith("```"):
        newline = text.find("\n")
        if newline == -1:
            return None
        text = text[newline + 1 :]
    if text.endswith("```"):
        text = text[: -len("```")]
    try:
        data = json.loads(text.strip())
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    name = data.get("name") or data.get("function")
    if not isinstance(name, str) or name not in allowed_names:
        return None
    arguments = data.get("arguments", {})
    if isinstance(arguments, str):
        try:
            decoded = json.loads(arguments)
        except ValueError:
            decoded = arguments
        arguments = decoded if isinstance(decoded, dict) else {}
    if not isinstance(arguments, dict):
        arguments = {}
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


class StreamFilter:
    def __init__(self, stops: list[str], tool_names: Any = ()) -> None:
        self.stops = stops
        self.tool_names = {name for name in tool_names if isinstance(name, str)}
        self.buffer = ""
        self.tool_buffer = ""
        self.in_tool = False
        self.stop_hit: str | None = None
        self.calls: list[dict[str, Any]] = []

    def feed(self, text: str) -> list[str]:
        if self.stop_hit is not None:
            return []
        self.buffer += text
        outputs: list[str] = []
        while self.buffer:
            if self.in_tool:
                combined = self.tool_buffer + self.buffer
                stop = earliest_stop(combined, self.stops)
                end = combined.find(TOOL_END)
                if stop is not None and (end == -1 or stop[0] < end):
                    self.stop_hit = stop[1]
                    self.buffer = ""
                    self.tool_buffer = ""
                    break
                if end == -1:
                    self.tool_buffer = combined
                    self.buffer = ""
                    break
                body = combined[:end]
                self.buffer = combined[end + len(TOOL_END) :]
                self.tool_buffer = ""
                self.in_tool = False
                _, parsed = parse_tool_calls(TOOL_MARKER + body + TOOL_END)
                self.calls.extend(parsed)
                continue
            marker = self.buffer.find(TOOL_MARKER)
            stop = earliest_stop(self.buffer, self.stops)
            if marker != -1 and (stop is None or marker < stop[0]):
                before = self.buffer[:marker]
                if before:
                    outputs.append(before)
                self.buffer = self.buffer[marker + len(TOOL_MARKER) :]
                self.in_tool = True
                self.tool_buffer = ""
                continue
            if stop is not None:
                before = self.buffer[: stop[0]]
                if before:
                    outputs.append(before)
                self.stop_hit = stop[1]
                self.buffer = ""
                break
            if self.tool_names:
                fence = self.buffer.find("```")
                if fence != -1:
                    close = self.buffer.find("```", fence + 3)
                    if close == -1:
                        if fence:
                            outputs.append(self.buffer[:fence])
                            self.buffer = self.buffer[fence:]
                        break
                    segment = self.buffer[fence : close + 3]
                    if fence:
                        outputs.append(self.buffer[:fence])
                    call = parse_fenced_tool_call(segment, self.tool_names)
                    if call is not None:
                        self.calls.append(call)
                    else:
                        outputs.append(segment)
                    self.buffer = self.buffer[close + 3 :]
                    continue
            safe, keep = hold_back(self.buffer, [TOOL_MARKER, *self.stops])
            if safe:
                outputs.append(safe)
            self.buffer = keep
            break
        if self.stop_hit is not None:
            self.buffer = ""
        return outputs

    def flush(self) -> list[str]:
        if self.in_tool or self.stop_hit is not None:
            self.buffer = ""
            return []
        text = self.buffer
        self.buffer = ""
        if self.tool_names and text.strip().startswith("```"):
            call = parse_fenced_tool_call(text, self.tool_names)
            if call is not None:
                self.calls.append(call)
                return []
        return [text] if text else []


def authorize(request: Request) -> None:
    if not TOKEN:
        raise HTTPException(status_code=503, detail="inference token is not configured")
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(value, TOKEN):
        raise HTTPException(
            status_code=401,
            detail="invalid inference token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def load_model() -> None:
    global _MODEL, _TOKENIZER
    with _LOAD_LOCK:
        if STATE["status"] == "ready":
            return
    started = time.perf_counter()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            device = "cuda"
            torch.backends.cuda.matmul.allow_tf32 = True
            dtype = torch.float16
        else:
            device = "cpu"
            dtype = torch.float32

        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        tokenizer.truncation_side = "left"
        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=dtype, low_cpu_mem_usage=True
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, torch_dtype=dtype, low_cpu_mem_usage=True
            )
        model.to(device)
        model.eval()
        _MODEL = model
        _TOKENIZER = tokenizer

        gpu = None
        total_mb = used_mb = None
        if device == "cuda":
            gpu = torch.cuda.get_device_name(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            total_mb = int(total_bytes / (1024 * 1024))
            used_mb = int((total_bytes - free_bytes) / (1024 * 1024))

        STATE.update(
            status="ready",
            loaded_at=time.time(),
            model_load_s=round(time.perf_counter() - started, 2),
            device=device,
            gpu=gpu,
            vram_total_mb=total_mb,
            vram_used_mb=used_mb,
            error=None,
        )
    except Exception as exc:
        STATE.update(
            status="error",
            error=f"{type(exc).__name__}: {exc}"[:500],
            model_load_s=round(time.perf_counter() - started, 2),
        )


def sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _run_generation(
    request: ChatRequest,
    out: "queue.Queue[tuple[str, Any]]",
    cancel: threading.Event,
) -> None:
    try:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        assert _MODEL is not None and _TOKENIZER is not None
        tools, choice_mode, named_tool = tool_policy(request)
        messages = template_messages(request)
        template_kwargs: dict[str, Any] = {}
        if tools:
            template_kwargs["tools"] = tools
        prompt = _TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        inputs = _TOKENIZER(prompt, return_tensors="pt").to(_MODEL.device)

        stops = stop_sequences(request.stop)
        halt = threading.Event()

        class StopGeneration(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return cancel.is_set() or halt.is_set()

        streamer = TextIteratorStreamer(
            _TOKENIZER, skip_prompt=True, skip_special_tokens=True, timeout=600.0
        )
        max_new_tokens = output_token_budget(request)
        check_context_budget(
            int(inputs["input_ids"].shape[1]), max_new_tokens, MAX_INPUT_TOKENS
        )
        temperature = request.temperature if request.temperature is not None else 0.7
        generate_kwargs: dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "temperature": max(temperature, 0.01),
            "top_p": request.top_p if request.top_p is not None else 0.95,
            "repetition_penalty": 1.05,
            "pad_token_id": _TOKENIZER.eos_token_id,
            "stopping_criteria": StoppingCriteriaList([StopGeneration()]),
        }
        holder: dict[str, Any] = {}

        def generate() -> None:
            try:
                holder["outputs"] = _MODEL.generate(**generate_kwargs)
            except Exception as exc:
                holder["error"] = exc
            finally:
                streamer.end()

        worker = threading.Thread(target=generate, daemon=True)
        started = time.perf_counter()
        first_token_at = None
        pieces: list[str] = []
        raw_parts: list[str] = []
        parser = StreamFilter(
            stops,
            [(tool.get("function") or {}).get("name") for tool in tools],
        )
        worker.start()

        def emit(text: str) -> None:
            if text:
                pieces.append(text)
                out.put(("delta", text))

        for text in streamer:
            if cancel.is_set():
                halt.set()
                break
            if not text:
                continue
            if first_token_at is None:
                first_token_at = time.perf_counter()
            raw_parts.append(text)
            for safe in parser.feed(text):
                emit(safe)
            if parser.stop_hit is not None:
                halt.set()
                break
        for safe in parser.flush():
            emit(safe)
        halt.set()
        worker.join(timeout=30)
        if "error" in holder:
            raise holder["error"]

        raw_text = "".join(raw_parts)
        calls = apply_tool_policy(parser.calls, choice_mode, named_tool)

        outputs = holder.get("outputs")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if outputs is not None:
            completion_tokens = int(outputs.shape[1]) - prompt_tokens
        else:
            completion_tokens = len(
                _TOKENIZER(raw_text, add_special_tokens=False)["input_ids"]
            )
        completion_tokens = max(completion_tokens, 0)
        finished = time.perf_counter()
        decode_s = max(finished - (first_token_at or started), 1e-6)
        if parser.stop_hit is not None or cancel.is_set():
            finish_reason = "stop"
        elif outputs is not None and completion_tokens >= max_new_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"
        stats = {
            "ttft_ms": round(((first_token_at or finished) - started) * 1000, 1),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "decode_tokens_per_s": round(completion_tokens / decode_s, 2),
            "total_ms": round((finished - started) * 1000, 1),
            "cancelled": cancel.is_set(),
            "tool_calls": len(calls),
            "finish_reason": finish_reason,
            "stop_sequence": parser.stop_hit,
        }
        if calls:
            out.put(("tool_calls", calls))
        out.put(("done", stats))
    except Exception as exc:
        out.put(("error", f"{type(exc).__name__}: {exc}"[:500]))


def api_key_dependency(request: Request) -> None:
    authorize(request)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("FREEHOST_SKIP_MODEL_LOAD") == "1":
        STATE.update(status="ready", device="test", model_load_s=0.0)
    else:
        threading.Thread(target=load_model, daemon=True).start()
    yield


app = FastAPI(title="FreeHost remote agent", version="0.1.0", lifespan=lifespan)


@app.get("/health", dependencies=[Depends(api_key_dependency)])
def health() -> JSONResponse:
    status = STATE["status"]
    payload = {key: value for key, value in STATE.items() if key != "last"}
    return JSONResponse(status_code=200 if status == "ready" else 503, content=payload)


@app.get("/v1/models", dependencies=[Depends(api_key_dependency)])
def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "owned_by": "freehost"}],
    }


@app.get("/stats", dependencies=[Depends(api_key_dependency)])
def stats() -> dict[str, Any]:
    return {"model": MODEL, "engine": ENGINE, "last": STATE["last"]}


def _completion_payload(
    request: ChatRequest,
    text: str,
    stats: dict[str, Any],
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls"
                if tool_calls
                else stats.get("finish_reason", "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": stats.get("prompt_tokens", 0),
            "completion_tokens": stats.get("completion_tokens", 0),
            "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
        },
        "freehost": stats,
    }


async def collect_completion(
    request: Request,
    events: "queue.Queue[tuple[str, Any]]",
    cancel: threading.Event,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    import asyncio

    pieces: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    try:
        while True:
            try:
                kind, value = await asyncio.to_thread(events.get, True, 0.2)
            except queue.Empty:
                if await request.is_disconnected():
                    cancel.set()
                    raise HTTPException(status_code=499, detail="client disconnected")
                continue
            if kind == "delta":
                pieces.append(value)
            elif kind == "tool_calls":
                tool_calls = value
            elif kind == "done":
                stats = value
                break
            else:
                raise HTTPException(status_code=502, detail=value)
    finally:
        cancel.set()
    return "".join(pieces), tool_calls, stats


@app.post("/v1/chat/completions", dependencies=[Depends(api_key_dependency)])
async def chat_completions(request: Request, body: ChatRequest):
    if STATE["status"] == "error":
        raise HTTPException(status_code=503, detail=f"model failed to load: {STATE['error']}")
    if STATE["status"] != "ready":
        raise HTTPException(status_code=503, detail="model is still loading")

    try:
        tool_policy(body)
        for message in body.messages:
            ensure_text_only(message.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
    cancel = threading.Event()
    threading.Thread(
        target=_run_generation, args=(body, events, cancel), daemon=True
    ).start()

    if not body.stream:
        text, tool_calls, stats = await collect_completion(request, events, cancel)
        STATE["last"] = stats
        return _completion_payload(body, text, stats, tool_calls)

    async def stream():
        sent_role = False
        try:
            while True:
                if await request.is_disconnected():
                    cancel.set()
                    break
                try:
                    kind, value = await asyncio.to_thread(events.get, True, 0.2)
                except queue.Empty:
                    continue
                if kind == "delta":
                    if not sent_role:
                        yield sse(chunk({"role": "assistant", "content": ""}))
                        sent_role = True
                    yield sse(chunk({"content": value}))
                elif kind == "tool_calls":
                    if not sent_role:
                        yield sse(chunk({"role": "assistant", "content": ""}))
                        sent_role = True
                    indexed = [
                        {"index": index, **call} for index, call in enumerate(value)
                    ]
                    yield sse(chunk({"tool_calls": indexed}))
                elif kind == "done":
                    STATE["last"] = value
                    finish = (
                        "tool_calls"
                        if value.get("tool_calls")
                        else value.get("finish_reason", "stop")
                    )
                    final = chunk({}, finish)
                    final["usage"] = {
                        "prompt_tokens": value.get("prompt_tokens", 0),
                        "completion_tokens": value.get("completion_tokens", 0),
                        "total_tokens": value.get("prompt_tokens", 0)
                        + value.get("completion_tokens", 0),
                    }
                    final["freehost"] = value
                    yield sse(final)
                    break
                else:
                    yield sse({"error": {"message": str(value), "type": "inference_error"}})
                    break
        finally:
            cancel.set()
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("FREEHOST_REMOTE_PORT", "18080")))
    args = parser.parse_args()
    if not TOKEN or len(TOKEN) < 24:
        raise SystemExit("FREEHOST_INFERENCE_TOKEN must be set to a strong random value")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=True)


if __name__ == "__main__":
    main()
