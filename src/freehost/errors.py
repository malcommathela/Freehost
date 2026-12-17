from enum import Enum
import re


class FreeHostError(Exception):
    pass


class ColabNotInstalled(FreeHostError):
    pass


class ColabAuthRequired(FreeHostError):
    pass


class ColabQuotaExceeded(FreeHostError):
    pass


class ColabCommandError(FreeHostError):
    def __init__(self, action: str, returncode: int, detail: str = "") -> None:
        self.action = action
        self.returncode = returncode
        self.detail = detail
        message = f"Colab {action} failed (exit {returncode})"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


class TunnelError(FreeHostError):
    pass


class RemoteInferenceError(FreeHostError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class RuntimeUnavailable(FreeHostError):
    pass


class UnsupportedContent(FreeHostError):
    pass


class InvalidRequest(FreeHostError):
    pass


class FailureCategory(str, Enum):
    TRANSIENT = "transient"
    TUNNEL = "tunnel"
    AGENT = "agent"
    RUNTIME_LOST = "runtime_lost"
    MODEL_LOAD = "model_load"
    GPU_OOM = "gpu_oom"
    GPU_UNAVAILABLE = "gpu_unavailable"
    AUTH = "auth"
    QUOTA = "quota"
    PERMANENT = "permanent"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


RETRYABLE_CATEGORIES = frozenset(
    {
        FailureCategory.TRANSIENT,
        FailureCategory.TUNNEL,
        FailureCategory.AGENT,
        FailureCategory.RUNTIME_LOST,
        FailureCategory.TIMEOUT,
    }
)

_OOM_HINTS = ("out of memory", "outofmemoryerror", "cuda oom", "torch.outofmemoryerror")
_GPU_HINTS = ("no gpu", "has no gpu", "cpu runtime", "cpu-only", "no cuda device", "gpu is not available")
_AUTH_HINTS = (
    "login required",
    "not authenticated",
    "authentication failed",
    "authentication is required",
    "reauthenticate",
    "token is invalid",
    "rejected the bearer token",
    "invalid inference token",
    "invalid or missing freehost api key",
    "http 401",
    "status 401",
    "unauthorized",
)
_QUOTA_HINTS = ("quota", "compute unit", "no capacity", "resource exhausted", "limit reached")
_TIMEOUT_HINTS = ("timed out", "timeout", "did not become ready within", "did not expose")
_MODEL_HINTS = (
    "failed to load",
    "model load",
    "snapshot is incomplete",
    "download failed",
    "model download",
    "no weight file",
    "requires bitsandbytes",
    "requires cuda",
    "compute capability",
)
_RUNTIME_LOST_HINTS = (
    "runtime is not provisioned",
    "runtime was lost",
    "runtime is not available",
    "session has no gpu",
    "not answering status",
    "session may have expired",
)
_AGENT_HINTS = (
    "remote agent",
    "remote inference is unreachable",
    "remote health",
    "model is still loading",
    "remote reported status",
)
_TUNNEL_HINTS = ("tunnel", "ssh", "proxycommand", "forwarded port")
_TRANSIENT_HINTS = (
    "connection refused",
    "connection reset",
    "temporarily unavailable",
    "network",
    "name resolution",
    "eof occurred",
    "broken pipe",
    "service unavailable",
    "http 502",
    "http 503",
    "http 429",
)


def classify_error(exc: BaseException | str) -> FailureCategory:
    if isinstance(exc, ColabAuthRequired):
        return FailureCategory.AUTH
    if isinstance(exc, ColabQuotaExceeded):
        return FailureCategory.QUOTA
    if isinstance(exc, ColabNotInstalled):
        return FailureCategory.PERMANENT
    if isinstance(exc, TunnelError):
        return FailureCategory.TUNNEL
    if isinstance(exc, (InvalidRequest, UnsupportedContent)):
        return FailureCategory.PERMANENT
    if isinstance(exc, RemoteInferenceError):
        if exc.status_code == 401:
            return FailureCategory.AUTH
        if exc.status_code == 429:
            return FailureCategory.QUOTA
        if exc.status_code in (502, 503):
            return FailureCategory.AGENT
        if exc.status_code is not None and exc.status_code < 500:
            return FailureCategory.PERMANENT
    text = str(exc).lower()
    if any(hint in text for hint in _OOM_HINTS):
        return FailureCategory.GPU_OOM
    if any(hint in text for hint in _AUTH_HINTS):
        return FailureCategory.AUTH
    if any(hint in text for hint in _QUOTA_HINTS):
        return FailureCategory.QUOTA
    if any(hint in text for hint in _GPU_HINTS):
        return FailureCategory.GPU_UNAVAILABLE
    if any(hint in text for hint in _TIMEOUT_HINTS):
        return FailureCategory.TIMEOUT
    if any(hint in text for hint in _MODEL_HINTS):
        return FailureCategory.MODEL_LOAD
    if any(hint in text for hint in _RUNTIME_LOST_HINTS):
        return FailureCategory.RUNTIME_LOST
    if any(hint in text for hint in _AGENT_HINTS):
        return FailureCategory.AGENT
    if any(hint in text for hint in _TUNNEL_HINTS):
        return FailureCategory.TUNNEL
    if any(hint in text for hint in _TRANSIENT_HINTS):
        return FailureCategory.TRANSIENT
    return FailureCategory.UNKNOWN


_SECRET_ASSIGNMENT = re.compile(
    r"(bearer\s+)\S+"
    r"|(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s\"',}]+"
    r"|(\b(?:token|api[-_]?key|apikey|password|passwd|secret|code|state|inference[-_]?token|freehost_(?:inference_token|api_key))\b\s*[\"']?\s*[:=]\s*[\"']?)[^\s\"',}&]+"
    r"|(\"(?:token|api[-_]?key|apikey|password|secret|inference_token)\"\s*:\s*\")[^\"]*\""
    , re.IGNORECASE
)
_KNOWN_TOKEN = re.compile(
    r"\bhf_[A-Za-z0-9]{8,}\b|\bsk-[A-Za-z0-9_-]{8,}\b|\bgh[op]_[A-Za-z0-9]{8,}\b|\bxox[bpars]-[A-Za-z0-9-]+\b"
)


def redact_secret(text: str, secrets: object = ()) -> str:
    if not text:
        return ""
    result = str(text)
    if isinstance(secrets, str):
        secrets = (secrets,)
    for secret in secrets or ():
        value = str(secret or "")
        if len(value) >= 8:
            result = result.replace(value, "<redacted>")
    result = _SECRET_ASSIGNMENT.sub(_redact_match, result)
    result = _KNOWN_TOKEN.sub("<redacted>", result)
    return result.strip()


def _redact_match(match: re.Match) -> str:
    whole = match.group(0)
    for index in (1, 2, 3, 4):
        marker = match.group(index)
        if marker:
            suffix = '"' if marker.endswith('"') else ""
            return whole[: whole.index(marker) + len(marker)] + "<redacted>" + suffix
    return "<redacted>"
