from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import logging
import os
from pathlib import Path
import secrets
import shlex
import tempfile
import time

from .colab import ColabCLI, Hardware, Session
from .config import Settings, preflight_issues, requirements_for
from .errors import (
    RETRYABLE_CATEGORIES,
    ColabNotInstalled,
    FailureCategory,
    FreeHostError,
    RuntimeUnavailable,
    TunnelError,
    classify_error,
    redact_secret,
)
from .remote import RemoteInference
from .tunnel import SSHTunnel


class Phase(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    PROVISIONING = "provisioning"
    LAUNCHING_AGENT = "launching_agent"
    TUNNELING = "tunneling"
    RESOLVING = "resolving"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    READY = "ready"
    RECOVERING = "recovering"
    DEGRADED = "degraded"
    FAILED = "failed"
    STOPPED = "stopped"


PHASE_TRANSITIONS: dict[Phase, frozenset[Phase]] = {
    Phase.IDLE: frozenset({Phase.STARTING, Phase.STOPPED}),
    Phase.STARTING: frozenset({Phase.PROVISIONING, Phase.FAILED, Phase.STOPPED}),
    Phase.PROVISIONING: frozenset(
        {Phase.LAUNCHING_AGENT, Phase.TUNNELING, Phase.RECOVERING, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.LAUNCHING_AGENT: frozenset(
        {Phase.TUNNELING, Phase.RESOLVING, Phase.DOWNLOADING, Phase.LOADING, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.TUNNELING: frozenset(
        {Phase.RESOLVING, Phase.DOWNLOADING, Phase.LOADING, Phase.READY, Phase.RECOVERING, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.RESOLVING: frozenset(
        {Phase.DOWNLOADING, Phase.LOADING, Phase.READY, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.DOWNLOADING: frozenset(
        {Phase.RESOLVING, Phase.LOADING, Phase.READY, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.LOADING: frozenset({Phase.DOWNLOADING, Phase.READY, Phase.FAILED, Phase.STOPPED}),
    Phase.READY: frozenset(
        {Phase.RECOVERING, Phase.DEGRADED, Phase.STARTING, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.RECOVERING: frozenset(
        {
            Phase.TUNNELING,
            Phase.LAUNCHING_AGENT,
            Phase.PROVISIONING,
            Phase.STARTING,
            Phase.READY,
            Phase.DEGRADED,
            Phase.FAILED,
            Phase.STOPPED,
        }
    ),
    Phase.DEGRADED: frozenset(
        {Phase.RECOVERING, Phase.READY, Phase.STARTING, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.FAILED: frozenset({Phase.STARTING, Phase.RECOVERING, Phase.STOPPED}),
    Phase.STOPPED: frozenset({Phase.STARTING, Phase.FAILED, Phase.STOPPED}),
}

_REMOTE_PHASES = {
    "resolving": Phase.RESOLVING,
    "downloading": Phase.DOWNLOADING,
    "loading": Phase.LOADING,
}

REMOTE_DIR = "/content/freehost"
AGENT_NAME = "remote_agent.py"
ENV_NAME = "env"
LOG_NAME = "server.log"

_BOOTSTRAP = """set -eu
mkdir -p /content/freehost
chmod 700 /content/freehost
chmod 600 /content/freehost/env
cd /content/freehost
if [ -f /content/freehost/agent.pid ]; then
  kill "$(cat /content/freehost/agent.pid)" >/dev/null 2>&1 || true
  sleep 1
fi
if ! python3 -c 'import fastapi, uvicorn, transformers, torch' >/dev/null 2>&1; then
  echo FREEHOST_BOOTSTRAP=installing
  python3 -m pip install -q --no-input fastapi uvicorn 'transformers>=4.45,<6'
fi
set -a
. /content/freehost/env
set +a
case "$FREEHOST_QUANTIZATION" in
  bnb-*)
    python3 -c 'import bitsandbytes' >/dev/null 2>&1 || python3 -m pip install -q --no-input bitsandbytes
    ;;
esac
nohup python3 remote_agent.py >> /content/freehost/server.log 2>&1 &
echo $! > /content/freehost/agent.pid
echo FREEHOST_PID=$!
"""


@dataclass
class Deployment:
    session: Session
    hardware: Hardware
    tunnel: SSHTunnel
    remote: RemoteInference
    token: str = ""


class ColabOrchestrator:
    def __init__(
        self,
        settings: Settings,
        *,
        colab: ColabCLI | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.colab = colab or ColabCLI(settings.colab_bin)
        self.log = logger or logging.getLogger("freehost")
        self.deployment: Deployment | None = None
        self._token = ""
        self._recovery_lock = asyncio.Lock()
        self.phase = Phase.IDLE
        self.phase_since = time.monotonic()
        self.phase_at = datetime.now(timezone.utc)
        self.last_error_category: FailureCategory | None = None
        self.recovery_attempts_used = 0
        self._recovery_task: asyncio.Task | None = None

    def _set_phase(self, phase: Phase) -> None:
        if phase is self.phase:
            return
        if phase not in PHASE_TRANSITIONS[self.phase]:
            raise ValueError(f"invalid lifecycle transition {self.phase.value} -> {phase.value}")
        self.phase = phase
        self.phase_since = time.monotonic()
        self.phase_at = datetime.now(timezone.utc)

    def mark_failed(self, exc: BaseException | str) -> None:
        self.last_error_category = classify_error(exc)
        try:
            self._set_phase(Phase.FAILED)
        except ValueError:
            self.phase = Phase.FAILED
            self.phase_since = time.monotonic()
            self.phase_at = datetime.now(timezone.utc)

    async def start(self) -> Deployment:
        self._set_phase(Phase.STARTING)
        self._set_phase(Phase.PROVISIONING)
        version = await asyncio.to_thread(self.colab.require_installed)
        self.log.info("Colab CLI %s detected", version)
        await asyncio.to_thread(self.colab.auth_state)
        session = await asyncio.to_thread(
            self.colab.ensure_session,
            self.settings.colab_session,
            self.settings.colab_gpu,
        )
        self.log.info(
            "Colab session %s %s",
            session.name,
            "reused" if session.reused else "created",
        )
        if session.reused:
            await asyncio.to_thread(self._release_managed_agent, session.name)
        hardware = await asyncio.to_thread(self.colab.hardware, session.name)
        if hardware.gpu_name:
            self.log.info(
                "Remote GPU: %s (%s MiB VRAM)", hardware.gpu_name, hardware.vram_total_mb
            )
        elif session.reused:
            raise RuntimeUnavailable(
                "the existing Colab session has no GPU; it may have been stopped and "
                "come back as a CPU runtime. Run `freehost down` to release it, then "
                "start FreeHost again to provision a GPU session."
            )
        else:
            self.log.warning("No GPU is visible on the Colab runtime; inference will be slow")

        requirements = requirements_for(self.settings)
        artifact_cached = await asyncio.to_thread(
            self._snapshot_cached, session.name, self.settings.model, requirements.revision
        )
        issues = preflight_issues(
            requirements.profile,
            precision=requirements.precision,
            disk_free_bytes=hardware.disk_free_bytes,
            ram_bytes=hardware.ram_bytes,
            vram_total_mb=hardware.vram_total_mb,
            vram_used_mb=hardware.vram_used_mb,
            disk_reserve_bytes=self.settings.disk_reserve_bytes,
            cache_max_bytes=self.settings.cache_max_bytes,
            require_gpu=requirements.precision != "fp16" or hardware.gpu_name is not None,
            override=self.settings.allow_resource_override,
            artifact_cached=artifact_cached,
        )
        if issues:
            raise RuntimeUnavailable(
                "model preflight failed before download: " + "; ".join(issues)
            )

        self._token = secrets.token_urlsafe(32)
        await asyncio.to_thread(self._upload, session.name, self._token)
        self._set_phase(Phase.LAUNCHING_AGENT)
        await asyncio.to_thread(self._launch_agent, session.name)
        self._set_phase(Phase.TUNNELING)

        tunnel = SSHTunnel(
            session=session.name,
            local_port=self.settings.remote_port,
            remote_port=self.settings.remote_port,
            ssh_key=self.settings.resolved_ssh_key(),
            colab_bin=self.settings.colab_bin,
        )
        remote: RemoteInference | None = None
        try:
            await asyncio.to_thread(tunnel.start)
            await asyncio.to_thread(tunnel.wait_for_port, 30.0)

            remote = RemoteInference(
                base_url=f"http://127.0.0.1:{self.settings.remote_port}",
                token=self._token,
                model=self.settings.model,
                model_id=self.settings.model_id,
                timeout=self.settings.request_timeout,
            )
            await self._wait_ready(remote, self.settings.boot_timeout)
        except BaseException as exc:
            self.mark_failed(exc)
            if remote is not None:
                try:
                    await asyncio.to_thread(self._diagnose, session.name)
                except BaseException:
                    pass
                try:
                    await remote.close()
                except BaseException:
                    pass
            try:
                await asyncio.to_thread(tunnel.stop)
            except BaseException:
                pass
            raise

        assert remote is not None
        self.deployment = Deployment(
            session=session,
            hardware=hardware,
            tunnel=tunnel,
            remote=remote,
            token=self._token,
        )
        self.last_error_category = None
        self.recovery_attempts_used = 0
        self._set_phase(Phase.READY)
        return self.deployment

    def _release_managed_agent(self, session: str) -> None:
        script = (
            "if [ -f /content/freehost/agent.pid ]; then "
            'kill "$(cat /content/freehost/agent.pid)" >/dev/null 2>&1 || true; '
            "sleep 1; fi"
        )
        try:
            self.colab.exec_shell(session, script, timeout=60.0)
        except FreeHostError:
            pass

    def _snapshot_cached(self, session: str, repo: str, revision: str | None) -> bool:
        code = (
            "import json\n"
            "from pathlib import Path\n"
            f"repo = {repo!r}\n"
            f"revision = {revision!r}\n"
            'root = Path("/content/freehost/hf/hub")\n'
            'repo_dir = root / ("models--" + repo.replace("/", "--"))\n'
            "if not revision:\n"
            "    try:\n"
            '        revision = (repo_dir / "refs" / "main").read_text().strip()\n'
            "    except OSError:\n"
            '        revision = ""\n'
            'snap = repo_dir / "snapshots" / revision if revision else repo_dir / "snapshots" / "missing"\n'
            "ok = snap.is_dir() and (snap / 'config.json').is_file()\n"
            "weights = list(snap.glob('*.safetensors')) + list(snap.glob('*.bin'))\n"
            "ok = ok and bool(weights) and all(p.stat().st_size > 0 for p in weights)\n"
            "ok = ok and ((snap / 'tokenizer_config.json').exists() or (snap / 'tokenizer.json').exists())\n"
            "index = snap / 'model.safetensors.index.json'\n"
            "if ok and index.is_file():\n"
            "    try:\n"
            "        shards = set(json.loads(index.read_text()).get('weight_map', {}).values())\n"
            "    except Exception:\n"
            "        ok = False\n"
            "    else:\n"
            "        ok = all((snap / shard).is_file() for shard in shards)\n"
            'print("FREEHOST_CACHED=1" if ok else "FREEHOST_CACHED=0")\n'
        )
        try:
            result = self.colab.exec_python(session, code, timeout=60.0)
        except FreeHostError:
            return False
        return "FREEHOST_CACHED=1" in (getattr(result, "stdout", "") or "")

    def _upload(self, session: str, token: str) -> None:
        agent = Path(__file__).with_name(AGENT_NAME)
        if not agent.exists():
            raise RuntimeUnavailable("remote inference agent is missing from the installation")
        self.colab.exec_shell(
            session,
            f"mkdir -p {REMOTE_DIR} && chmod 700 {REMOTE_DIR}",
            timeout=60.0,
        )
        self.colab.upload(session, str(agent), f"{REMOTE_DIR}/{AGENT_NAME}")

        requirements = requirements_for(self.settings)
        values = {
            "FREEHOST_MODEL": self.settings.model,
            "FREEHOST_QUANTIZATION": requirements.precision,
            "FREEHOST_MODEL_REVISION": requirements.revision or "",
            "FREEHOST_EXPECTED_ARTIFACT_BYTES": str(requirements.artifact_bytes or ""),
            "FREEHOST_MIN_RAM_BYTES": str(requirements.min_ram_bytes or ""),
            "FREEHOST_MIN_VRAM_BYTES": str(requirements.min_vram_bytes or ""),
            "FREEHOST_INFERENCE_TOKEN": token,
            "FREEHOST_REMOTE_PORT": str(self.settings.remote_port),
            "FREEHOST_MAX_INPUT_TOKENS": str(self.settings.context_tokens),
            "FREEHOST_MAX_OUTPUT_TOKENS": str(self.settings.output_tokens),
            "HF_HOME": f"{REMOTE_DIR}/hf",
            "PYTHONUNBUFFERED": "1",
            "FREEHOST_CACHE_MAX_BYTES": str(self.settings.cache_max_bytes),
            "FREEHOST_DISK_RESERVE_BYTES": str(self.settings.disk_reserve_bytes),
            "FREEHOST_ALLOW_RESOURCE_OVERRIDE": "1" if self.settings.allow_resource_override else "0",
        }
        descriptor, path = tempfile.mkstemp(prefix="freehost-env-", suffix=".sh")
        try:
            try:
                os.fchmod(descriptor, 0o600)
            except (AttributeError, OSError):
                pass
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                for key, value in values.items():
                    handle.write(f"{key}={shlex.quote(value)}\n")
            self.colab.upload(session, path, f"{REMOTE_DIR}/{ENV_NAME}")
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _launch_agent(self, session: str) -> None:
        result = self.colab.exec_shell(session, _BOOTSTRAP, timeout=300.0)
        marker = "FREEHOST_PID="
        if marker not in result.stdout:
            raise RuntimeUnavailable(
                "remote agent did not report a process id; check the Colab session"
            )

    async def _wait_ready(self, remote: RemoteInference, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        last = "no response"
        while time.monotonic() < deadline:
            try:
                state = await remote.health()
            except TunnelError as exc:
                last = str(exc)
            except FreeHostError as exc:
                last = str(exc)
            else:
                status = state.get("status")
                remote_phase = _REMOTE_PHASES.get(str(state.get("phase") or ""))
                if remote_phase is not None and remote_phase is not self.phase:
                    try:
                        self._set_phase(remote_phase)
                    except ValueError:
                        self.phase = remote_phase
                        self.phase_since = time.monotonic()
                        self.phase_at = datetime.now(timezone.utc)
                if status == "ready":
                    self.log.info(
                        "Remote model ready: %s on %s in %ss",
                        state.get("model"),
                        state.get("device"),
                        state.get("model_load_s"),
                    )
                    return state
                if status == "error":
                    raise RuntimeUnavailable(
                        "remote model failed to load: "
                        + redact_secret(str(state.get("error") or "unknown error"), [self._token])
                    )
                last = str(status or "unknown")
            await asyncio.sleep(2.0)
        raise RuntimeUnavailable(
            "remote inference did not become ready within "
            f"{timeout:.0f}s ({redact_secret(str(last), [self._token])})"
        )

    def _diagnose(self, session: str) -> None:
        code = (
            "from pathlib import Path\n"
            "path = Path('/content/freehost/server.log')\n"
            "print(path.read_text(errors='replace')[-4000:] if path.exists() else 'no log')\n"
        )
        try:
            result = self.colab.exec_python(session, code, timeout=60.0)
        except FreeHostError as exc:
            self.log.warning(
                "remote diagnostics unavailable: %s", redact_secret(str(exc), [self._token])
            )
            return
        output = (result.stdout or "").strip()
        if output:
            self.log.warning(
                "remote agent log tail:\n%s", redact_secret(output[-2000:], [self._token])
            )

    def _force_phase(self, phase: Phase) -> None:
        self.phase = phase
        self.phase_since = time.monotonic()
        self.phase_at = datetime.now(timezone.utc)

    def _enter_phase(self, phase: Phase) -> None:
        try:
            self._set_phase(phase)
        except ValueError:
            self._force_phase(phase)

    async def ensure_ready(self) -> Deployment:
        if self.deployment is None:
            raise RuntimeUnavailable("Colab runtime is not provisioned")
        task = self._recovery_task
        if task is None or task.done():
            task = asyncio.create_task(self._recover())
            self._recovery_task = task
        return await asyncio.shield(task)

    async def _recover(self) -> Deployment:
        deployment = self.deployment
        if deployment is None:
            raise RuntimeUnavailable("Colab runtime is not provisioned")
        self.recovery_attempts_used = 0
        try:
            state = await deployment.remote.health()
            if state.get("status") == "ready":
                return deployment
            last_error: BaseException = RuntimeUnavailable(
                f"remote reported status '{state.get('status')}'"
            )
        except FreeHostError as exc:
            last_error = exc

        self.log.warning("remote health check failed; starting bounded recovery (%s)", last_error)
        self._enter_phase(Phase.RECOVERING)
        attempts = self.settings.recovery_attempts
        for attempt in range(1, attempts + 1):
            self.recovery_attempts_used = attempt
            if attempt > 1 and self.settings.recovery_backoff_seconds > 0:
                await asyncio.sleep(
                    min(self.settings.recovery_backoff_seconds * (2 ** (attempt - 2)), 8.0)
                )
            current = self.deployment or deployment
            try:
                if attempt == 1:
                    self.log.warning("recovery attempt 1: restarting the SSH tunnel")
                    await self._restart_tunnel(current)
                elif attempt == 2:
                    self.log.warning("recovery attempt 2: relaunching the remote agent")
                    await asyncio.to_thread(self._launch_agent, current.session.name)
                    self._enter_phase(Phase.TUNNELING)
                    await self._restart_tunnel(current)
                else:
                    self.log.warning("recovery attempt %s: reprovisioning the Colab session", attempt)
                    current = await self._reprovision(current)
                await self._wait_ready(current.remote, 60.0)
            except FreeHostError as exc:
                last_error = exc
                self.last_error_category = classify_error(exc)
                if self.last_error_category not in RETRYABLE_CATEGORIES and (
                    self.last_error_category is not FailureCategory.UNKNOWN
                ):
                    break
                continue
            self.last_error_category = None
            self._enter_phase(Phase.READY)
            return self.deployment or current

        self._enter_phase(Phase.DEGRADED)
        self.last_error_category = classify_error(last_error)
        await asyncio.to_thread(self._diagnose, deployment.session.name)
        raise RuntimeUnavailable(
            "remote runtime was lost and could not be recovered after "
            f"{attempts} bounded attempt(s). Restart FreeHost to reprovision the "
            f"Colab session. Details: {redact_secret(str(last_error), [self._token])}"
        ) from last_error

    async def _restart_tunnel(self, deployment: Deployment) -> None:
        await asyncio.to_thread(deployment.tunnel.stop)
        await asyncio.to_thread(deployment.tunnel.start)
        await asyncio.to_thread(deployment.tunnel.wait_for_port, 30.0)

    async def _reprovision(self, deployment: Deployment) -> Deployment:
        try:
            await deployment.remote.close()
        except Exception:
            pass
        try:
            await asyncio.to_thread(deployment.tunnel.stop)
        except Exception:
            pass
        if self.deployment is deployment:
            self.deployment = None
        return await self.start()

    async def probe(self, timeout: float = 3.0) -> dict:
        deployment = self.deployment
        if deployment is None:
            raise RuntimeUnavailable("Colab runtime is not provisioned")
        return await deployment.remote.health(timeout=timeout)

    @property
    def recovering(self) -> bool:
        return self._recovery_task is not None and not self._recovery_task.done()

    async def stop(self, *, stop_session: bool = False) -> None:
        task = self._recovery_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        deployment = self.deployment
        self.deployment = None
        self._enter_phase(Phase.STOPPED)
        if deployment is not None:
            await deployment.remote.close()
            await asyncio.to_thread(deployment.tunnel.stop)
        if stop_session:
            try:
                await asyncio.to_thread(self.colab.stop, self.settings.colab_session)
            except ColabNotInstalled:
                pass


class RuntimeManager:
    """Owns background provisioning so the local API can start immediately."""

    def __init__(self, settings: Settings, *, logger: logging.Logger | None = None) -> None:
        self.settings = settings
        self.log = logger or logging.getLogger("freehost")
        self.orchestrator = ColabOrchestrator(settings, logger=self.log)
        self.runtime: RemoteInference | None = None
        self.status = "idle"
        self.error: str | None = None
        self.recovery_error: str | None = None
        self.state: dict = {}
        self._task: asyncio.Task | None = None
        self._probe_lock = asyncio.Lock()
        self._created_at = datetime.now(timezone.utc)
        self._started_monotonic: float | None = None
        self._started_at: datetime | None = None
        self._phase = "idle"
        self._phase_since = time.monotonic()
        self._error_category: FailureCategory | None = None
        self.startup_attempts = 0
        self._remote_state: dict = {}

    def _sync_phase(self) -> str:
        raw = getattr(self.orchestrator, "phase", None)
        if raw is not None:
            value = raw.value if isinstance(raw, Phase) else str(raw)
        else:
            value = {
                "idle": "idle",
                "starting": "starting",
                "ready": "ready",
                "degraded": "degraded",
                "error": "failed",
            }.get(self.status, self.status)
        if getattr(self.orchestrator, "recovering", False):
            value = Phase.RECOVERING.value
        if value != self._phase:
            self._phase = value
            self._phase_since = time.monotonic()
        return value

    def _set_error_category(self, source: BaseException | str | None) -> None:
        self._error_category = classify_error(source) if source else None

    def start_background(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self.status = "starting"
        self.startup_attempts += 1
        if self._started_monotonic is None:
            self._started_monotonic = time.monotonic()
            self._started_at = datetime.now(timezone.utc)
        self._task = asyncio.create_task(self._initialize())

    async def _initialize(self) -> None:
        try:
            deployment = await self.orchestrator.start()
            self.runtime = deployment.remote
            self.state = {
                "hardware": deployment.hardware.as_dict(),
                "session": deployment.session.name,
                "model": self.settings.model,
            }
            self.status = "ready"
            self.error = None
            self.recovery_error = None
            self._error_category = None
            self._remote_state = {}
        except FreeHostError as exc:
            self.error = redact_secret(str(exc))
            self._set_error_category(exc)
            self.status = "error"
            mark_failed = getattr(self.orchestrator, "mark_failed", None)
            if callable(mark_failed):
                mark_failed(exc)
            self.log.error("Colab provisioning failed: %s", self.error)
        except Exception as exc:
            self.error = redact_secret(f"{type(exc).__name__}: {exc}")
            self._set_error_category(exc)
            self.status = "error"
            mark_failed = getattr(self.orchestrator, "mark_failed", None)
            if callable(mark_failed):
                mark_failed(exc)
            self.log.exception("unexpected Colab provisioning failure")

    def _snapshot(self) -> dict:
        phase = self._sync_phase()
        deployment = getattr(self.orchestrator, "deployment", None)
        tunnel = getattr(deployment, "tunnel", None) if deployment is not None else None
        tunnel_alive = tunnel.is_alive() if tunnel is not None and hasattr(tunnel, "is_alive") else None
        category = self._error_category
        if category is None:
            source = self.error or self.recovery_error
            category = classify_error(source) if source else None
        now = time.monotonic()
        return {
            "status": self.status,
            "phase": phase,
            "ready": self.status == "ready" and not getattr(self.orchestrator, "recovering", False),
            "error": self.error,
            "recovery_error": self.recovery_error,
            "error_category": category.value if category is not None else None,
            "recovering": bool(getattr(self.orchestrator, "recovering", False)),
            "recovery_attempts_used": int(getattr(self.orchestrator, "recovery_attempts_used", 0) or 0),
            "startup_attempts": self.startup_attempts,
            "precision": requirements_for(self.settings).precision,
            "model_id": self.settings.model_id,
            "hf_model": self.settings.model,
            "tunnel_alive": tunnel_alive,
            "remote": dict(self._remote_state) if self._remote_state else None,
            "started_at": self._started_at.isoformat() if self._started_at else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(now - self._started_monotonic, 3) if self._started_monotonic else None,
            "phase_elapsed_seconds": round(now - self._phase_since, 3),
            **self.state,
        }

    async def readiness(self, timeout: float = 3.0) -> dict:
        if self.status != "ready" and self.status != "degraded":
            return self._snapshot()
        if self.runtime is None:
            self.status = "degraded"
            self.recovery_error = "Colab runtime is not available"
            return self._snapshot()
        if self.orchestrator.recovering:
            snapshot = self._snapshot()
            snapshot["ready"] = False
            snapshot["recovering"] = True
            return snapshot
        async with self._probe_lock:
            if self.orchestrator.recovering:
                snapshot = self._snapshot()
                snapshot["ready"] = False
                snapshot["recovering"] = True
                return snapshot
            try:
                state = await asyncio.wait_for(
                    self.orchestrator.probe(timeout=timeout), timeout + 1.0
                )
            except (TimeoutError, asyncio.TimeoutError):
                self.status = "degraded"
                self.recovery_error = (
                    f"readiness probe timed out after {timeout + 1.0:.1f}s"
                )
                self._set_error_category(self.recovery_error)
                return self._snapshot()
            except FreeHostError as exc:
                self.status = "degraded"
                self.recovery_error = redact_secret(str(exc))
                self._set_error_category(exc)
                return self._snapshot()
            self._remote_state = {
                key: state[key]
                for key in (
                    "status",
                    "phase",
                    "model",
                    "device",
                    "gpu",
                    "vram_total_mb",
                    "vram_used_mb",
                    "cache_bytes",
                    "disk_free_bytes",
                    "revision",
                    "quantization",
                    "artifact_bytes",
                    "cache_hit",
                    "download_s",
                    "model_load_s",
                    "loaded_at",
                    "error",
                )
                if key in state
            }
            remote_status = state.get("status")
            if remote_status == "ready":
                self.status = "ready"
                self.recovery_error = None
                self._error_category = None
            else:
                self.status = "degraded"
                self.recovery_error = f"remote reported status '{remote_status}'"
                self._set_error_category(self.recovery_error)
                self.error = self.error if remote_status != "error" else redact_secret(str(state.get("error")))
            return self._snapshot()

    async def ensure_ready(self) -> RemoteInference:
        while True:
            if self.status == "starting":
                task = self._task
                if task is None:
                    raise RuntimeUnavailable(
                        "Colab runtime is still provisioning but no startup task is running"
                    )
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    if task.cancelled():
                        raise RuntimeUnavailable(
                            "FreeHost startup was cancelled before the runtime became ready"
                        ) from None
                    raise
                except Exception:
                    pass
                if self.status == "starting":
                    raise RuntimeUnavailable(
                        "Colab runtime provisioning ended without becoming ready"
                    )
                continue
            if self.status == "error":
                category = self._error_category or classify_error(self.error or "")
                budget = max(1, self.settings.recovery_attempts)
                if category in RETRYABLE_CATEGORIES and self.startup_attempts < budget:
                    self.log.warning(
                        "startup failed with a retryable error (%s); retrying provisioning (%s/%s)",
                        category.value,
                        self.startup_attempts + 1,
                        budget,
                    )
                    self.error = None
                    self._error_category = None
                    self.start_background()
                    continue
                raise RuntimeUnavailable(self.error or "Colab runtime failed to start")
            break
        if self.runtime is None:
            raise RuntimeUnavailable("Colab runtime is not available")
        try:
            await self.orchestrator.ensure_ready()
        except FreeHostError as exc:
            self.status = "degraded"
            self.recovery_error = redact_secret(str(exc))
            self._set_error_category(exc)
            raise
        self.status = "ready"
        self.recovery_error = None
        self._error_category = None
        return self.runtime

    async def close(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        await self.orchestrator.stop()
