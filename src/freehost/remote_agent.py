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


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None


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
        messages = [
            {"role": message.role, "content": flatten_content(message.content)}
            for message in request.messages
        ]
        prompt = _TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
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
        worker.start()
        for text in streamer:
            if cancel.is_set():
                break
            if text:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                pieces.append(text)
                out.put(("delta", text))
        worker.join(timeout=30)
        if "error" in holder:
            raise holder["error"]

        outputs = holder.get("outputs")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if outputs is not None:
            completion_tokens = int(outputs.shape[1]) - prompt_tokens
        else:
            completion_tokens = len(_TOKENIZER("".join(pieces), add_special_tokens=False)["input_ids"])
        finished = time.perf_counter()
        decode_s = max(finished - (first_token_at or started), 1e-6)
        stats = {
            "ttft_ms": round(((first_token_at or finished) - started) * 1000, 1),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max(completion_tokens, 0),
            "decode_tokens_per_s": round(max(completion_tokens, 0) / decode_s, 2),
            "total_ms": round((finished - started) * 1000, 1),
            "cancelled": cancel.is_set(),
        }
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


def _completion_payload(request: ChatRequest, text: str, stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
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
        stats: dict[str, Any] = {}
        while True:
            kind, value = await asyncio.to_thread(events.get)
            if kind == "delta":
                pieces.append(value)
            elif kind == "done":
                stats = value
                break
            else:
                raise HTTPException(status_code=502, detail=value)
        STATE["last"] = stats
        return _completion_payload(body, "".join(pieces), stats)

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
                elif kind == "done":
                    STATE["last"] = value
                    final = chunk({}, "stop")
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
