from dataclasses import dataclass
import os
from pathlib import Path

DEFAULT_CACHE_MAX_BYTES = 20 * 1024**3
DEFAULT_DISK_RESERVE_BYTES = 2 * 1024**3
QUANTIZATIONS = ("fp16", "bnb-4bit", "bnb-8bit")


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    hf_id: str
    context_tokens: int = 32768
    output_tokens: int = 2048
    revision: str | None = None
    artifact_bytes: int | None = None
    min_ram_bytes: int | None = None
    min_vram_bytes: int | None = None
    precision: str = "fp16"
    license: str = ""
    resources_source: str = "estimate"


_GIB = 1024**3
DEFAULT_MODEL_ID = "qwen2.5-3b-instruct"
MODEL_PROFILES: dict[str, ModelProfile] = {
    profile.model_id: profile
    for profile in (
        ModelProfile(
            "qwen2.5-1.5b-instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
            revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            artifact_bytes=3_098_973_447,
            min_ram_bytes=4 * _GIB,
            min_vram_bytes=3_400_000_000,
            license="apache-2.0",
            resources_source="measured-vram-t4-2026-12-09; artifact=hf-tree@revision; ram=estimate",
        ),
        ModelProfile(
            "qwen2.5-3b-instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
            artifact_bytes=6_183_464_935,
            min_ram_bytes=7 * _GIB,
            min_vram_bytes=6_600_000_000,
            license="see repo LICENSE",
            resources_source="measured-vram-t4-2026-12-09; artifact=hf-tree@revision; ram=estimate",
        ),
        ModelProfile(
            "qwen3-4b-instruct-2507",
            "Qwen/Qwen3-4B-Instruct-2507",
            revision="cdbee75f17c01a7cc42f958dc650907174af0554",
            artifact_bytes=8_060_917_568,
            min_ram_bytes=9 * _GIB,
            min_vram_bytes=8_100_000_000,
            license="apache-2.0",
            resources_source="measured-vram-t4-2026-12-09; artifact=hf-tree@revision; ram=estimate",
        ),
        ModelProfile(
            "qwen2.5-coder-3b-instruct",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            revision="488639f1ff808d1d3d0ba301aef8c11461451ec5",
            artifact_bytes=6_183_465_285,
            min_ram_bytes=7 * _GIB,
            min_vram_bytes=6_500_000_000,
            license="see repo LICENSE",
            resources_source="measured-vram-t4-2026-12-09; artifact=hf-tree@revision; ram=estimate",
        ),
        ModelProfile(
            "qwen2.5-3b-instruct-bnb4",
            "Qwen/Qwen2.5-3B-Instruct",
            revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
            artifact_bytes=6_183_464_935,
            min_ram_bytes=9 * _GIB,
            min_vram_bytes=2_400_000_000,
            precision="bnb-4bit",
            license="see repo LICENSE",
            resources_source="measured-t4-2026-12-11/12 peak-vram=2140733440 peak-rss=6596042752 (experiments/issue16/results.json + api-e2e-results.json); artifact=hf-tree@revision; bitsandbytes 0.51.0",
        ),
    )
}


def precision_vram_bytes(profile: ModelProfile, precision: str) -> int | None:
    if precision == profile.precision:
        return profile.min_vram_bytes
    if profile.artifact_bytes is None:
        return None
    if precision == "bnb-4bit":
        return int(profile.artifact_bytes * 0.35) + 512 * 1024**2
    if precision == "bnb-8bit":
        return int(profile.artifact_bytes * 0.60) + 512 * 1024**2
    if precision == "fp16":
        return int(profile.artifact_bytes * 1.05) + 1536 * 1024**2
    return None


def precision_ram_bytes(profile: ModelProfile, precision: str) -> int | None:
    if precision == profile.precision:
        return profile.min_ram_bytes
    if profile.artifact_bytes is None:
        return None
    if precision in {"bnb-4bit", "bnb-8bit"}:
        return int(profile.artifact_bytes * 0.8) + 2 * _GIB
    return int(profile.artifact_bytes * 1.2) + 2 * _GIB


@dataclass(frozen=True)
class ModelRequirements:
    profile: ModelProfile
    precision: str
    revision: str | None
    artifact_bytes: int | None
    min_ram_bytes: int | None
    min_vram_bytes: int | None
    known: bool


def requirements_for(settings: "Settings") -> ModelRequirements:
    profile = MODEL_PROFILES.get(settings.model_id)
    if profile is None or profile.hf_id != settings.model:
        precision = settings.quantization or "fp16"
        custom = ModelProfile(
            settings.model_id,
            settings.model,
            precision=precision,
            resources_source="custom-unknown",
        )
        return ModelRequirements(
            profile=custom,
            precision=precision,
            revision=settings.model_revision,
            artifact_bytes=None,
            min_ram_bytes=None,
            min_vram_bytes=None,
            known=False,
        )
    precision = settings.quantization or profile.precision
    return ModelRequirements(
        profile=profile,
        precision=precision,
        revision=settings.model_revision or profile.revision,
        artifact_bytes=profile.artifact_bytes,
        min_ram_bytes=precision_ram_bytes(profile, precision),
        min_vram_bytes=precision_vram_bytes(profile, precision),
        known=True,
    )


def preflight_issues(
    profile: ModelProfile,
    *,
    precision: str | None = None,
    disk_free_bytes: int | None = None,
    ram_bytes: int | None = None,
    vram_total_mb: int | None = None,
    vram_used_mb: int | None = None,
    disk_reserve_bytes: int = DEFAULT_DISK_RESERVE_BYTES,
    cache_max_bytes: int | None = None,
    cache_used_bytes: int | None = None,
    require_gpu: bool = False,
    override: bool = False,
    artifact_cached: bool = False,
) -> list[str]:
    precision = precision or profile.precision
    if precision not in QUANTIZATIONS:
        return [f"unsupported precision '{precision}'"]
    artifact = profile.artifact_bytes
    min_ram = precision_ram_bytes(profile, precision)
    min_vram = precision_vram_bytes(profile, precision)
    issues: list[str] = []
    if artifact is not None and cache_max_bytes is not None and artifact > cache_max_bytes:
        issues.append(
            f"cache: model artifact {artifact} bytes exceeds FREEHOST_CACHE_MAX_BYTES {cache_max_bytes}"
        )
    if override:
        return [issue for issue in issues if issue.startswith("cache:")]
    if artifact is None and min_ram is None and min_vram is None:
        issues.append(
            f"model requirements unknown for {profile.hf_id}: no measured or estimated artifact/RAM/VRAM; "
            "set FREEHOST_ALLOW_RESOURCE_OVERRIDE=1 to proceed with remote metadata preflight"
        )
        return issues
    if artifact is not None:
        if disk_free_bytes is None:
            issues.append("disk: free disk could not be measured")
        elif artifact_cached:
            if disk_free_bytes < disk_reserve_bytes:
                issues.append(
                    f"disk: {disk_free_bytes} bytes free is below the {disk_reserve_bytes} byte "
                    "reserve (complete snapshot already cached; no download needed)"
                )
        elif disk_free_bytes < artifact + disk_reserve_bytes:
            issues.append(
                f"disk: {disk_free_bytes} bytes free, need artifact {artifact} bytes "
                f"plus reserve {disk_reserve_bytes} bytes"
            )
        if (
            not artifact_cached
            and cache_max_bytes is not None
            and cache_used_bytes is not None
            and cache_used_bytes + artifact > cache_max_bytes
        ):
            issues.append(
                f"cache: cached {cache_used_bytes} bytes + artifact {artifact} bytes "
                f"would exceed FREEHOST_CACHE_MAX_BYTES {cache_max_bytes}"
            )
    if min_ram is not None:
        if ram_bytes is None:
            issues.append("RAM: total RAM could not be measured")
        elif ram_bytes < min_ram:
            issues.append(f"RAM: {ram_bytes} bytes measured, need at least {min_ram} bytes")
    if require_gpu and vram_total_mb is None:
        issues.append(f"VRAM: precision {precision} requires a GPU but none was detected")
    elif min_vram is not None and vram_total_mb is not None:
        free_vram = int(vram_total_mb) * 1024**2 - int(vram_used_mb or 0) * 1024**2
        if free_vram < min_vram:
            issues.append(
                f"VRAM: {free_vram} bytes free ({vram_used_mb or 0} MiB used of {vram_total_mb} MiB), "
                f"need at least {min_vram} bytes for {precision}"
            )
    elif min_vram is not None and require_gpu:
        issues.append("VRAM: GPU memory could not be measured")
    return issues


def check_preflight(profile: ModelProfile, **kwargs) -> None:
    issues = preflight_issues(profile, **kwargs)
    if issues:
        raise ValueError("model preflight failed: " + "; ".join(issues))


def model_profile(model_id: str) -> ModelProfile | None:
    return MODEL_PROFILES.get(model_id)


def freehost_config_dir() -> Path:
    override = os.getenv("FREEHOST_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "freehost"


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
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    model_id: str = DEFAULT_MODEL_ID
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
    recovery_attempts: int = 3
    recovery_backoff_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.cache_max_bytes <= 0:
            raise ValueError("cache_max_bytes must be positive")
        if self.disk_reserve_bytes < 0:
            raise ValueError("disk_reserve_bytes must not be negative")
        if self.recovery_attempts < 0:
            raise ValueError("recovery_attempts must not be negative")
        if self.recovery_backoff_seconds < 0:
            raise ValueError("recovery_backoff_seconds must not be negative")
        object.__setattr__(self, "quantization", normalize_quantization(self.quantization))
        if self.model_revision is not None and not self.model_revision.strip():
            raise ValueError("model_revision must not be blank")

    @classmethod
    def from_env(cls) -> "Settings":
        model_id = os.getenv("FREEHOST_MODEL_ID", DEFAULT_MODEL_ID)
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
            model = MODEL_PROFILES[DEFAULT_MODEL_ID].hf_id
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
            recovery_attempts=parse_positive_int(
                os.getenv("FREEHOST_RECOVERY_ATTEMPTS"),
                3,
                "FREEHOST_RECOVERY_ATTEMPTS",
                allow_zero=True,
            ),
            recovery_backoff_seconds=float(os.getenv("FREEHOST_RECOVERY_BACKOFF_SECONDS", "1.0")),
        )

    def resolved_ssh_key(self) -> Path:
        return Path(os.path.expanduser(self.ssh_key))
