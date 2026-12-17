from __future__ import annotations

from dataclasses import dataclass
import os
import re
import subprocess
import tempfile
from typing import Protocol, Sequence

from .errors import (
    ColabAuthRequired,
    ColabCommandError,
    ColabNotInstalled,
    ColabQuotaExceeded,
    FreeHostError,
)

_VERSION = re.compile(r"Version:\s*(\S+)")
_AUTH_HINTS = (
    "visit this url",
    "authorization code",
    "could not read the oauth token",
    "reauthenticate",
)
_QUOTA_HINTS = (
    "quota",
    "compute unit",
    "resource exhausted",
    "insufficient",
    "limit reached",
    "no capacity",
)
_AUTH_FAILURE_HINTS = (
    "authentication failed",
    "unauthorized",
    "http 401",
    "token is invalid",
    "session may have expired",
)

_HARDWARE_SCRIPT = r"""
echo FREEHOST_HW_BEGIN
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null || echo FREEHOST_NO_GPU
free -b | awk '/^Mem:/{print "FREEHOST_RAM_BYTES=" $2}'
df -B1 /content | awk 'NR==2{print "FREEHOST_DISK_FREE_BYTES=" $4}'
python3 -c 'import sys; print("FREEHOST_PYTHON=" + sys.version.split()[0])' 2>/dev/null || true
echo FREEHOST_HW_END
"""


def redact(text: str) -> str:
    from .errors import redact_secret

    return redact_secret(text)


@dataclass(frozen=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def output(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()


class CommandRunner(Protocol):
    def run(self, args: Sequence[str], *, timeout: float) -> CommandResult:
        ...


class SubprocessRunner:
    def run(self, args: Sequence[str], *, timeout: float) -> CommandResult:
        argv = [str(arg) for arg in args]
        try:
            process = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
        except FileNotFoundError as exc:
            raise ColabNotInstalled(
                f"Colab CLI executable '{argv[0]}' was not found. "
                "Install it in WSL2 with `uv tool install google-colab-cli`."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ColabCommandError(
                "command", 124, f"timed out after {timeout:.0f}s"
            ) from exc
        return CommandResult(
            args=tuple(argv),
            returncode=process.returncode,
            stdout=process.stdout or "",
            stderr=process.stderr or "",
        )


@dataclass(frozen=True)
class Hardware:
    gpu_name: str | None
    vram_total_mb: int | None
    vram_used_mb: int | None
    ram_bytes: int | None
    disk_free_bytes: int | None
    python_version: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "gpu": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "vram_used_mb": self.vram_used_mb,
            "ram_bytes": self.ram_bytes,
            "disk_free_bytes": self.disk_free_bytes,
            "python": self.python_version,
        }


@dataclass(frozen=True)
class Session:
    name: str
    reused: bool


class ColabCLI:
    """Thin adapter over the official `colab` CLI.

    Control-plane authentication is owned by the CLI. This adapter never reads,
    prints or stores OAuth material.
    """

    def __init__(
        self,
        binary: str = "colab",
        *,
        runner: CommandRunner | None = None,
    ) -> None:
        self.binary = binary
        self.runner = runner or SubprocessRunner()

    def _run(self, *args: str, timeout: float = 120.0) -> CommandResult:
        return self.runner.run([self.binary, *args], timeout=timeout)

    def version(self) -> str | None:
        try:
            result = self._run("version", timeout=30.0)
        except ColabNotInstalled:
            return None
        if result.returncode != 0:
            return None
        match = _VERSION.search(result.output)
        return match.group(1) if match else None

    def require_installed(self) -> str:
        version = self.version()
        if version is None:
            raise ColabNotInstalled(
                "Colab CLI was not found or is not runnable in WSL2. "
                "Install it with `uv tool install google-colab-cli` and reopen the shell."
            )
        return version

    def auth_state(self) -> str:
        result = self._run("sessions", timeout=60.0)
        text = result.output.lower()
        if result.returncode == 0:
            return "authenticated"
        if any(hint in text for hint in _AUTH_HINTS):
            raise ColabAuthRequired(
                "Colab CLI is not authenticated. Run `colab sessions` in a WSL2 "
                "terminal, open the printed URL, approve access, and paste the code "
                "at the prompt. Never commit or share the resulting token."
            )
        self._raise_for("authentication check", result)

    def session(self, name: str) -> Session | None:
        result = self._run("status", "-s", name, timeout=60.0)
        if result.returncode == 0:
            return Session(name=name, reused=True)
        text = result.output.lower()
        if any(hint in text for hint in _AUTH_HINTS):
            raise ColabAuthRequired(
                "Colab session lookup requires authentication. Run `colab sessions` "
                "in WSL2 to sign in."
            )
        return None

    def ensure_session(self, name: str, gpu: str) -> Session:
        existing = self.session(name)
        if existing is not None:
            return existing

        result = self._run("new", "-s", name, "--gpu", gpu, timeout=600.0)
        if result.returncode == 0:
            return Session(name=name, reused=False)

        text = result.output.lower()
        if "already exists" in text or "already active" in text:
            existing = self.session(name)
            if existing is not None:
                return existing
            detail = redact(result.output)[:300]
            raise ColabCommandError(
                "session creation",
                result.returncode,
                "the session name is already claimed but is not answering status checks. "
                "FreeHost will not stop a session it may not own. Inspect it with "
                f"`colab status -s {name}` or clear it explicitly with `freehost down`. "
                f"Details: {detail}",
            )

        self._raise_for("session creation", result)

    def hardware(self, name: str) -> Hardware:
        result = self.exec_shell(name, _HARDWARE_SCRIPT, timeout=120.0)
        if result.returncode != 0 or "FREEHOST_HW_BEGIN" not in result.stdout:
            detail = redact(result.stderr or result.stdout)
            raise ColabCommandError("hardware inspection", result.returncode, detail)

        body = result.stdout.split("FREEHOST_HW_BEGIN", 1)[1].split("FREEHOST_HW_END", 1)[0]
        gpu_name: str | None = None
        vram_total: int | None = None
        vram_used: int | None = None
        ram: int | None = None
        disk: int | None = None
        python: str | None = None

        for line in body.splitlines():
            line = line.strip()
            if not line or line == "FREEHOST_NO_GPU":
                continue
            if line.startswith("FREEHOST_RAM_BYTES="):
                ram = _int_or_none(line.split("=", 1)[1])
            elif line.startswith("FREEHOST_DISK_FREE_BYTES="):
                disk = _int_or_none(line.split("=", 1)[1])
            elif line.startswith("FREEHOST_PYTHON="):
                python = line.split("=", 1)[1]
            elif "," in line:
                parts = [part.strip() for part in line.split(",")]
                if len(parts) >= 3:
                    gpu_name = parts[0]
                    vram_total = _int_or_none(parts[1])
                    vram_used = _int_or_none(parts[2])

        return Hardware(
            gpu_name=gpu_name,
            vram_total_mb=vram_total,
            vram_used_mb=vram_used,
            ram_bytes=ram,
            disk_free_bytes=disk,
            python_version=python,
        )

    def exec_shell(
        self, name: str, script: str, *, timeout: float = 120.0
    ) -> CommandResult:
        result = self._run(
            "ssh", "-s", name, "--", "bash", "-lc", script, timeout=timeout
        )
        if result.returncode != 0:
            self._raise_for("remote command", result)
        return result

    def exec_python(
        self, name: str, code: str, *, timeout: float = 120.0
    ) -> CommandResult:
        descriptor, path = tempfile.mkstemp(prefix="freehost-exec-", suffix=".py")
        try:
            try:
                os.fchmod(descriptor, 0o600)
            except (AttributeError, OSError):
                pass
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(code)
            result = self._run(
                "exec", "-s", name, "-f", path, timeout=timeout
            )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if result.returncode != 0:
            self._raise_for("remote Python execution", result)
        return result

    def upload(self, name: str, local_path: str, remote_path: str) -> None:
        result = self._run(
            "upload", "-s", name, local_path, remote_path, timeout=180.0
        )
        if result.returncode != 0:
            self._raise_for("file upload", result)

    def stop(self, name: str) -> bool:
        result = self._run("stop", "-s", name, timeout=120.0)
        if result.returncode == 0:
            return True
        text = result.output.lower()
        if "not found" in text or "no session" in text:
            return False
        self._raise_for("session stop", result)

    def _raise_for(self, action: str, result: CommandResult) -> None:
        text = result.output
        lower = text.lower()
        detail = redact(text)[:600]
        if any(hint in lower for hint in _AUTH_HINTS):
            raise ColabAuthRequired(
                "Colab authentication is required or has expired. Run "
                "`colab sessions` in WSL2 and sign in again."
            )
        if any(hint in lower for hint in _QUOTA_HINTS):
            raise ColabQuotaExceeded(
                f"Colab {action} was rejected for quota or capacity reasons: {detail}"
            )
        if any(hint in lower for hint in _AUTH_FAILURE_HINTS):
            raise ColabAuthRequired(
                f"Colab {action} failed because authentication is no longer valid: {detail}"
            )
        raise ColabCommandError(action, result.returncode, detail)


def _int_or_none(value: str) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
