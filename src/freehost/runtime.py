from collections.abc import AsyncIterator
import asyncio
import time
import uuid
from typing import Any, Protocol


class Runtime(Protocol):
    name: str

    async def list_models(self) -> list[dict[str, Any]]:
        ...

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        ...

    async def complete_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        ...


class MockRuntime:
    """Deterministic runtime used to test the local contract without a GPU."""

    name = "freehost-mock"

    async def list_models(self) -> list[dict[str, Any]]:
        return [{"id": self.name, "object": "model", "owned_by": "freehost"}]

    async def generate(self, prompt: str) -> AsyncIterator[str]:
        response = (
            "FreeHost received your request. "
            "This mock response proves incremental delivery. "
            "Set FREEHOST_RUNTIME=colab to use a real remote model."
        )
        for token in response.split(" "):
            await asyncio.sleep(0.02)
            yield token + " "

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        messages = payload.get("messages") or []
        prompt = str(messages[-1].get("content", "")) if messages else ""
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        yield {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        started = time.perf_counter()
        first = None
        pieces: list[str] = []
        async for token in self.generate(prompt):
            if first is None:
                first = time.perf_counter()
            pieces.append(token)
            yield {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.name,
                "choices": [
                    {"index": 0, "delta": {"content": token}, "finish_reason": None}
                ],
            }
        finished = time.perf_counter()
        text = "".join(pieces)
        yield {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "freehost": {
                "ttft_ms": round(((first or finished) - started) * 1000, 1),
                "completion_tokens": len(pieces),
                "decode_tokens_per_s": round(
                    len(pieces) / max(finished - (first or started), 1e-6), 2
                ),
                "total_ms": round((finished - started) * 1000, 1),
                "mock": True,
            },
        }

    async def complete_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        pieces: list[str] = []
        final: dict[str, Any] = {}
        async for chunk in self.stream_chat(payload):
            delta = chunk["choices"][0].get("delta") or {}
            if "content" in delta:
                pieces.append(delta["content"])
            if chunk["choices"][0].get("finish_reason"):
                final = chunk
        text = "".join(pieces)
        metrics = final.get("freehost", {})
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": metrics.get("completion_tokens", 0),
                "total_tokens": metrics.get("completion_tokens", 0),
            },
            "freehost": metrics,
        }
