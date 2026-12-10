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
MAX_INPUT_TOKENS = int(os.getenv("FREEHOST_MAX_INPUT_TOKENS", "8192"))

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
    temperature: float | None = None
    top_p: float | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stop: Any = None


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


def split_stream_text(buffer: str) -> tuple[str, str]:
    """Hold back any suffix that could be the start of a tool-call marker."""
    marker = TOOL_MARKER
    for size in range(min(len(buffer), len(marker) - 1), 0, -1):
        if buffer.endswith(marker[:size]):
            return buffer[:-size], buffer[-size:]
    return buffer, ""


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
        template_kwargs: dict[str, Any] = {}
        if request.tools:
            template_kwargs["tools"] = request.tools
        prompt = _TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        inputs = _TOKENIZER(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        ).to(_MODEL.device)

        class Cancelled(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return cancel.is_set()

        streamer = TextIteratorStreamer(
            _TOKENIZER, skip_prompt=True, skip_special_tokens=True, timeout=600.0
        )
        max_new_tokens = min(max(int(request.max_tokens or 512), 1), 2048)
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
            "stopping_criteria": StoppingCriteriaList([Cancelled()]),
        }
        holder: dict[str, Any] = {}

        def generate() -> None:
            try:
                holder["outputs"] = _MODEL.generate(**generate_kwargs)
            except Exception as exc:  # surfaced through the queue below
                holder["error"] = exc

        worker = threading.Thread(target=generate, daemon=True)
        started = time.perf_counter()
        first_token_at = None
        pieces: list[str] = []
        full: list[str] = []
        buffer = ""
        tool_mode = False
        worker.start()
        for text in streamer:
            if cancel.is_set():
                break
            if not text:
                continue
            if first_token_at is None:
                first_token_at = time.perf_counter()
            full.append(text)
            if tool_mode:
                buffer += text
                continue
            buffer += text
            if TOOL_MARKER in buffer:
                before, _, rest = buffer.partition(TOOL_MARKER)
                if before:
                    pieces.append(before)
                    out.put(("delta", before))
                buffer = rest
                tool_mode = True
                continue
            safe, buffer = split_stream_text(buffer)
            if safe:
                pieces.append(safe)
                out.put(("delta", safe))
        worker.join(timeout=30)
        if "error" in holder:
            raise holder["error"]
        if not tool_mode and buffer:
            pieces.append(buffer)
            out.put(("delta", buffer))

        raw_text = "".join(full)
        _, tool_calls = parse_tool_calls(raw_text)

        outputs = holder.get("outputs")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if outputs is not None:
            completion_tokens = int(outputs.shape[1]) - prompt_tokens
        else:
            completion_tokens = len(
                _TOKENIZER(raw_text, add_special_tokens=False)["input_ids"]
            )
        finished = time.perf_counter()
        decode_s = max(finished - (first_token_at or started), 1e-6)
        stats = {
            "ttft_ms": round(((first_token_at or finished) - started) * 1000, 1),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max(completion_tokens, 0),
            "decode_tokens_per_s": round(max(completion_tokens, 0) / decode_s, 2),
            "total_ms": round((finished - started) * 1000, 1),
            "cancelled": cancel.is_set(),
            "tool_calls": len(tool_calls),
        }
        if tool_calls:
            out.put(("tool_calls", tool_calls))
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
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": stats.get("prompt_tokens", 0),
            "completion_tokens": stats.get("completion_tokens", 0),
            "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
        },
        "freehost": stats,
    }


@app.post("/v1/chat/completions", dependencies=[Depends(api_key_dependency)])
async def chat_completions(request: Request, body: ChatRequest):
    if STATE["status"] == "error":
        raise HTTPException(status_code=503, detail=f"model failed to load: {STATE['error']}")
    if STATE["status"] != "ready":
        raise HTTPException(status_code=503, detail="model is still loading")

    import asyncio

    events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
    cancel = threading.Event()
    threading.Thread(
        target=_run_generation, args=(body, events, cancel), daemon=True
    ).start()

    if not body.stream:
        pieces: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        stats: dict[str, Any] = {}
        while True:
            kind, value = await asyncio.to_thread(events.get)
            if kind == "delta":
                pieces.append(value)
            elif kind == "tool_calls":
                tool_calls = value
            elif kind == "done":
                stats = value
                break
            else:
                raise HTTPException(status_code=502, detail=value)
        STATE["last"] = stats
        return _completion_payload(body, "".join(pieces), stats, tool_calls)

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
                    finish = "tool_calls" if value.get("tool_calls") else "stop"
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
