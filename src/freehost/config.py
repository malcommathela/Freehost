from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8787
    runtime: str = "mock"
    colab_bin: str = "colab"
    colab_session: str = "freehost"
    colab_gpu: str = "T4"
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    model_id: str = "qwen2.5-1.5b-instruct"
    remote_port: int = 18080
    ssh_key: str = "~/.ssh/id_ed25519"
    boot_timeout: float = 300.0
    request_timeout: float = 300.0
    context_tokens: int = 16384
    output_tokens: int = 2048

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.getenv("FREEHOST_HOST", "127.0.0.1"),
            port=int(os.getenv("FREEHOST_PORT", "8787")),
            runtime=os.getenv("FREEHOST_RUNTIME", "mock"),
            colab_bin=os.getenv("FREEHOST_COLAB_BIN", "colab"),
            colab_session=os.getenv("FREEHOST_COLAB_SESSION", "freehost"),
            colab_gpu=os.getenv("FREEHOST_COLAB_GPU", "T4"),
            model=os.getenv("FREEHOST_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
            model_id=os.getenv("FREEHOST_MODEL_ID", "qwen2.5-1.5b-instruct"),
            remote_port=int(os.getenv("FREEHOST_REMOTE_PORT", "18080")),
            ssh_key=os.getenv("FREEHOST_SSH_KEY", "~/.ssh/id_ed25519"),
            boot_timeout=float(os.getenv("FREEHOST_BOOT_TIMEOUT", "300")),
            request_timeout=float(os.getenv("FREEHOST_REQUEST_TIMEOUT", "300")),
            context_tokens=int(os.getenv("FREEHOST_CONTEXT_TOKENS", "16384")),
            output_tokens=int(os.getenv("FREEHOST_OUTPUT_TOKENS", "2048")),
        )

    def resolved_ssh_key(self) -> Path:
        return Path(os.path.expanduser(self.ssh_key))
