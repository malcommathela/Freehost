from collections.abc import AsyncIterator
from typing import Protocol
import asyncio


class Runtime(Protocol):
    name: str

    async def generate(self, prompt: str) -> AsyncIterator[str]:
        ...


class MockRuntime:
    # Deterministic implementation for testing incremental delivery.
    name = "freehost-mock"

    async def generate(self, prompt: str) -> AsyncIterator[str]:
        response = (
            "FreeHost received your request. "
            "This mock response proves incremental delivery. "
            "The next milestone connects this interface to a real Colab model."
        )
        for token in response.split(" "):
            await asyncio.sleep(0.035)
            yield token + " "
