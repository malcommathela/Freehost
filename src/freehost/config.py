from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8787
    runtime: str = "mock"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.getenv("FREEHOST_HOST", "127.0.0.1"),
            port=int(os.getenv("FREEHOST_PORT", "8787")),
            runtime=os.getenv("FREEHOST_RUNTIME", "mock"),
        )
