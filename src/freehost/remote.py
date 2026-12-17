from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .errors import RemoteInferenceError, TunnelError, redact_secret


async def iter_sse(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Yield parsed SSE JSON objects as each event completes."""
    data: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if data:
                raw = "\n".join(data)
                data.clear()
                if raw.strip() == "[DONE]":
                    return
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise RemoteInferenceError(
                        f"remote sent malformed SSE data: {redact_secret(raw[:200])}"
                    ) from exc
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        raw = "\n".join(data)
        if raw.strip() != "[DONE]":
            yield json.loads(raw)


class RemoteInference:
    """OpenAI-compatible client for the agent behind the SSH tunnel."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        model: str,
        model_id: str,
        timeout: float = 300.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url
        self.token = token
        self.model = model
        self.model_id = model_id
        self.timeout = timeout
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
            trust_env=False,
        )
        self._owns_client = client is None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    async def health(self, timeout: float = 10.0) -> dict[str, Any]:
        try:
            response = await self._client.get(
                "/health", headers=self._headers(), timeout=timeout
            )
        except httpx.HTTPError as exc:
            raise TunnelError(
                f"remote inference is unreachable through the tunnel: {redact_secret(str(exc), [self.token])}"
            ) from exc
        if response.status_code in (200, 503):
            try:
                return response.json()
            except ValueError as exc:
                raise RemoteInferenceError("remote health response was not JSON") from exc
        if response.status_code == 401:
            raise RemoteInferenceError("remote inference rejected the bearer token")
        raise RemoteInferenceError(
            f"remote health check failed with HTTP {response.status_code}"
        )

    async def cache_status(self) -> dict[str, Any]:
        try:
            response = await self._client.get("/cache", headers=self._headers(), timeout=15.0)
        except httpx.HTTPError as exc:
            raise TunnelError(f"remote cache status is unreachable: {redact_secret(str(exc), [self.token])}") from exc
        if response.status_code != 200:
            raise RemoteInferenceError(
                _error_message(response.status_code, response.text, [self.token]),
                status_code=response.status_code,
            )
        return response.json()

    async def prune_cache(self, max_bytes: int | None = None) -> dict[str, Any]:
        try:
            response = await self._client.post(
                "/cache/prune",
                headers=self._headers(),
                json={"max_bytes": max_bytes},
                timeout=120.0,
            )
        except httpx.HTTPError as exc:
            raise TunnelError(f"remote cache prune is unreachable: {redact_secret(str(exc), [self.token])}") from exc
        if response.status_code != 200:
            raise RemoteInferenceError(
                _error_message(response.status_code, response.text, [self.token]),
                status_code=response.status_code,
            )
        return response.json()

    async def list_models(self) -> list[dict[str, Any]]:
        response = await self._client.get(
            "/v1/models", headers=self._headers(), timeout=15.0
        )
        if response.status_code != 200:
            raise RemoteInferenceError(
                f"remote model listing failed with HTTP {response.status_code}"
            )
        return response.json().get("data", [])

    async def stream_chat(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        body = dict(payload)
        body["stream"] = True
        try:
            async with self._client.stream(
                "POST",
                "/v1/chat/completions",
                json=body,
                headers=self._headers(),
                timeout=httpx.Timeout(self.timeout, connect=15.0),
            ) as response:
                if response.status_code != 200:
                    raw = (await response.aread()).decode("utf-8", errors="replace")
                    raise RemoteInferenceError(
                        _error_message(response.status_code, raw, [self.token]),
                        status_code=response.status_code,
                    )
                async for item in iter_sse(response):
                    if "error" in item:
                        message = item["error"]
                        if isinstance(message, dict):
                            message = message.get("message", "remote generation failed")
                        raise RemoteInferenceError(redact_secret(str(message)[:500], [self.token]))
                    yield item
        except httpx.HTTPError as exc:
            raise TunnelError(
                f"streaming connection to the remote runtime failed: {redact_secret(str(exc), [self.token])}"
            ) from exc

    async def complete_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        body["stream"] = False
        try:
            response = await self._client.post(
                "/v1/chat/completions",
                json=body,
                headers=self._headers(),
                timeout=httpx.Timeout(self.timeout, connect=15.0),
            )
        except httpx.HTTPError as exc:
            raise TunnelError(
                f"request to the remote runtime failed: {redact_secret(str(exc), [self.token])}"
            ) from exc
        if response.status_code != 200:
            raise RemoteInferenceError(
                _error_message(response.status_code, response.text, [self.token]),
                status_code=response.status_code,
            )
        return response.json()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _error_message(status: int, raw: str, secrets: object = ()) -> str:
    detail = raw.strip()[:500]
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            detail = str(data.get("detail") or data.get("error") or detail)[:500]
    except ValueError:
        pass
    return f"remote inference returned HTTP {status}: {redact_secret(detail, secrets)}"
