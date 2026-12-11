from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    hf_id: str
    context_tokens: int = 32768
    output_tokens: int = 2048


MODEL_PROFILES: dict[str, ModelProfile] = {
    profile.model_id: profile
    for profile in (
        ModelProfile("qwen2.5-1.5b-instruct", "Qwen/Qwen2.5-1.5B-Instruct"),
        ModelProfile("qwen2.5-3b-instruct", "Qwen/Qwen2.5-3B-Instruct"),
        ModelProfile("qwen3-4b-instruct-2507", "Qwen/Qwen3-4B-Instruct-2507"),
        ModelProfile("qwen2.5-coder-3b-instruct", "Qwen/Qwen2.5-Coder-3B-Instruct"),
    )
}


def model_profile(model_id: str) -> ModelProfile | None:
    return MODEL_PROFILES.get(model_id)


def freehost_config_dir() -> Path:
    override = os.getenv("FREEHOST_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "freehost"


DEFAULT_CACHE_MAX_BYTES = 20 * 1024**3
DEFAULT_DISK_RESERVE_BYTES = 2 * 1024**3
QUANTIZATIONS = ("fp16", "bnb-4bit", "bnb-8bit")


def normalize_quantization(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "none"}:
        return None
    if normalized == "fp16":
        return "fp16"
    if normalized in QUANTIZATIONS:
        return normalized
    raise ValueError(
        f"unsupported FREEHOST_QUANTIZATION '{value}'; supported: {', '.join(QUANTIZATIONS)}"
    )


def parse_positive_int(value: str | None, default: int, name: str, *, allow_zero: bool = False) -> int:
    if value is None:
        return default
    parsed = int(value)
    if parsed < 0 or (parsed == 0 and not allow_zero):
        raise ValueError(f"{name} must be positive, got {parsed}")
    return parsed


def human_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TiB"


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
    context_tokens: int = 32768
    output_tokens: int = 2048
    api_key: str = ""
    cache_max_bytes: int = DEFAULT_CACHE_MAX_BYTES
    disk_reserve_bytes: int = DEFAULT_DISK_RESERVE_BYTES
    quantization: str | None = None
    model_revision: str | None = None
    allow_resource_override: bool = False

    def __post_init__(self) -> None:
        if self.cache_max_bytes <= 0:
            raise ValueError("cache_max_bytes must be positive")
        if self.disk_reserve_bytes < 0:
            raise ValueError("disk_reserve_bytes must not be negative")
        object.__setattr__(self, "quantization", normalize_quantization(self.quantization))
        if self.model_revision is not None and not self.model_revision.strip():
            raise ValueError("model_revision must not be blank")

    @classmethod
    def from_env(cls) -> "Settings":
        model_id = os.getenv("FREEHOST_MODEL_ID", "qwen2.5-1.5b-instruct")
        profile = MODEL_PROFILES.get(model_id)
        explicit_model = os.getenv("FREEHOST_MODEL")
        if profile is None and explicit_model is None and "FREEHOST_MODEL_ID" in os.environ:
            supported = ", ".join(sorted(MODEL_PROFILES))
            raise ValueError(
                f"unknown FREEHOST_MODEL_ID '{model_id}'; supported models: {supported} "
                "(or set FREEHOST_MODEL explicitly for a custom Hugging Face model)"
            )
        if explicit_model is not None:
            model = explicit_model
        elif profile is not None:
            model = profile.hf_id
        else:
            model = "Qwen/Qwen2.5-1.5B-Instruct"
        default_context = str(profile.context_tokens) if profile else "32768"
        default_output = str(profile.output_tokens) if profile else "2048"
        return cls(
            host=os.getenv("FREEHOST_HOST", "127.0.0.1"),
            port=int(os.getenv("FREEHOST_PORT", "8787")),
            runtime=os.getenv("FREEHOST_RUNTIME", "mock"),
            colab_bin=os.getenv("FREEHOST_COLAB_BIN", "colab"),
            colab_session=os.getenv("FREEHOST_COLAB_SESSION", "freehost"),
            colab_gpu=os.getenv("FREEHOST_COLAB_GPU", "T4"),
            model=model,
            model_id=model_id,
            remote_port=int(os.getenv("FREEHOST_REMOTE_PORT", "18080")),
            ssh_key=os.getenv("FREEHOST_SSH_KEY", "~/.ssh/id_ed25519"),
            boot_timeout=float(os.getenv("FREEHOST_BOOT_TIMEOUT", "300")),
            request_timeout=float(os.getenv("FREEHOST_REQUEST_TIMEOUT", "300")),
            context_tokens=int(os.getenv("FREEHOST_CONTEXT_TOKENS", default_context)),
            output_tokens=int(os.getenv("FREEHOST_OUTPUT_TOKENS", default_output)),
            api_key=os.getenv("FREEHOST_API_KEY", ""),
            cache_max_bytes=parse_positive_int(
                os.getenv("FREEHOST_CACHE_MAX_BYTES"), DEFAULT_CACHE_MAX_BYTES, "FREEHOST_CACHE_MAX_BYTES"
            ),
            disk_reserve_bytes=parse_positive_int(
                os.getenv("FREEHOST_DISK_RESERVE_BYTES"),
                DEFAULT_DISK_RESERVE_BYTES,
                "FREEHOST_DISK_RESERVE_BYTES",
                allow_zero=True,
            ),
            quantization=normalize_quantization(os.getenv("FREEHOST_QUANTIZATION")),
            model_revision=os.getenv("FREEHOST_MODEL_REVISION") or None,
            allow_resource_override=os.getenv("FREEHOST_ALLOW_RESOURCE_OVERRIDE", "").strip().lower()
            in {"1", "true", "yes"},
        )

    def resolved_ssh_key(self) -> Path:
        return Path(os.path.expanduser(self.ssh_key))
