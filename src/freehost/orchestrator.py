from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import secrets
import shlex
import tempfile
import time

from .colab import ColabCLI, Hardware, Session
from .config import Settings, preflight_issues, requirements_for
from .errors import ColabNotInstalled, FreeHostError, RuntimeUnavailable, TunnelError
from .remote import RemoteInference
from .tunnel import SSHTunnel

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

    async def start(self) -> Deployment:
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
        await asyncio.to_thread(self._launch_agent, session.name)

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
        except BaseException:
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
                        f"remote model failed to load: {state.get('error')}"
                    )
                last = str(status or "unknown")
            await asyncio.sleep(2.0)
        raise RuntimeUnavailable(
            f"remote inference did not become ready within {timeout:.0f}s ({last})"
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
            self.log.warning("remote diagnostics unavailable: %s", exc)
            return
        output = (result.stdout or "").strip()
        if output:
            self.log.warning("remote agent log tail:\n%s", output[-2000:])

    async def ensure_ready(self) -> Deployment:
        async with self._recovery_lock:
            deployment = self.deployment
            if deployment is None:
                raise RuntimeUnavailable("Colab runtime is not provisioned")
            try:
                state = await deployment.remote.health()
                if state.get("status") == "ready":
                    return deployment
            except FreeHostError:
                pass

            self.log.warning("remote health check failed; restarting the SSH tunnel")
            await asyncio.to_thread(deployment.tunnel.stop)
            await asyncio.to_thread(deployment.tunnel.start)
            await asyncio.to_thread(deployment.tunnel.wait_for_port, 30.0)
            try:
                await self._wait_ready(deployment.remote, 60.0)
            except FreeHostError as exc:
                await asyncio.to_thread(self._diagnose, deployment.session.name)
                raise RuntimeUnavailable(
                    "remote runtime was lost and could not be recovered. "
                    "Restart FreeHost to reprovision the Colab session. "
                    f"Details: {exc}"
                ) from exc
            return deployment

    async def probe(self, timeout: float = 3.0) -> dict:
        deployment = self.deployment
        if deployment is None:
            raise RuntimeUnavailable("Colab runtime is not provisioned")
        return await deployment.remote.health(timeout=timeout)

    @property
    def recovering(self) -> bool:
        return self._recovery_lock.locked()

    async def stop(self, *, stop_session: bool = False) -> None:
        deployment = self.deployment
        self.deployment = None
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

    def start_background(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self.status = "starting"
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
        except FreeHostError as exc:
            self.error = str(exc)
            self.status = "error"
            self.log.error("Colab provisioning failed: %s", exc)
        except Exception as exc:  # keep the API alive and expose a safe error
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "error"
            self.log.exception("unexpected Colab provisioning failure")

    def _snapshot(self) -> dict:
        return {
            "status": self.status,
            "ready": self.status == "ready",
            "error": self.error,
            "recovery_error": self.recovery_error,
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
                return self._snapshot()
            except FreeHostError as exc:
                self.status = "degraded"
                self.recovery_error = str(exc)
                return self._snapshot()
            remote_status = state.get("status")
            if remote_status == "ready":
                self.status = "ready"
                self.recovery_error = None
            else:
                self.status = "degraded"
                self.recovery_error = f"remote reported status '{remote_status}'"
                self.error = self.error if remote_status != "error" else str(state.get("error"))
            return self._snapshot()

    async def ensure_ready(self) -> RemoteInference:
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
        if self.status == "error":
            raise RuntimeUnavailable(self.error or "Colab runtime failed to start")
        if self.runtime is None:
            raise RuntimeUnavailable("Colab runtime is not available")
        try:
            await self.orchestrator.ensure_ready()
        except FreeHostError as exc:
            self.status = "degraded"
            self.recovery_error = str(exc)
            raise
        self.status = "ready"
        self.recovery_error = None
        return self.runtime

    async def close(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        await self.orchestrator.stop()
