import json
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .runtime import MockRuntime


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "freehost-mock"
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


def create_app() -> FastAPI:
    app = FastAPI(title="FreeHost", version="0.1.0")
    runtime = MockRuntime()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "runtime": runtime.name}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": runtime.name, "object": "model", "owned_by": "freehost"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatRequest):
        if request.model != runtime.name:
            raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")

        prompt = request.messages[-1].content
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        if request.stream:
            async def events():
                async for chunk in runtime.generate(prompt):
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": runtime.name,
                        "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"

                final_payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": runtime.name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_payload)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        chunks = []
        async for chunk in runtime.generate(prompt):
            chunks.append(chunk)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": runtime.name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "".join(chunks)},
                "finish_reason": "stop",
            }],
        }

    return app


app = create_app()
