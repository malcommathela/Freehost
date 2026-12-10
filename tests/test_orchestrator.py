import asyncio
from pathlib import Path

import pytest

from freehost.config import Settings
from freehost.errors import RuntimeUnavailable
from freehost.orchestrator import ColabOrchestrator, Deployment, RuntimeManager, _BOOTSTRAP


class FakeColab:
    def __init__(self):
        self.uploads = []
        self.commands = []

    def upload(self, session, local_path, remote_path):
        self.uploads.append((remote_path, Path(local_path).read_text(encoding="utf-8")))

    def exec_shell(self, session, script, timeout=120.0):
        self.commands.append(script)
        return None


def test_upload_sends_agent_and_private_env_without_leaking_token():
    fake = FakeColab()
    settings = Settings(model="Qwen/Qwen2.5-1.5B-Instruct", remote_port=18080)
    orchestrator = ColabOrchestrator(settings, colab=fake)

    orchestrator._upload("freehost", "super-secret-token")

    assert [path for path, _ in fake.uploads] == [
        "/content/freehost/remote_agent.py",
        "/content/freehost/env",
    ]
    env = dict(fake.uploads)["/content/freehost/env"]
    assert "FREEHOST_INFERENCE_TOKEN=super-secret-token" in env
    assert "FREEHOST_MODEL=Qwen/Qwen2.5-1.5B-Instruct" in env
    assert "super-secret-token" not in _BOOTSTRAP


def test_bootstrap_sources_env_and_restarts_agent():
    assert "set -a" in _BOOTSTRAP
    assert ". /content/freehost/env" in _BOOTSTRAP
    assert "agent.pid" in _BOOTSTRAP
    assert "nohup python3 remote_agent.py" in _BOOTSTRAP
    assert "127.0.0.1" not in _BOOTSTRAP


class FailingOrchestrator:
    async def start(self):
        raise RuntimeUnavailable("colab login required")

    async def stop(self):
        pass


def test_manager_surfaces_provisioning_failure_as_runtime_unavailable():
    manager = RuntimeManager(Settings(runtime="colab"))
    manager.orchestrator = FailingOrchestrator()

    asyncio.run(manager._initialize())

    assert manager.status == "error"
    assert "colab login required" in manager.error
    with pytest.raises(RuntimeUnavailable):
        asyncio.run(manager.ensure_ready())


class FlakyOrchestrator:
    def __init__(self, failures):
        self.failures = failures
        self.stopped = False

    async def start(self):
        raise AssertionError("unused")

    async def stop(self):
        self.stopped = True

    async def ensure_ready(self):
        if self.failures:
            self.failures -= 1
            raise RuntimeUnavailable("tunnel lost")


def test_recovery_failure_degrades_without_terminal_error_then_clears():
    manager = RuntimeManager(Settings(runtime="colab"))
    manager.orchestrator = FlakyOrchestrator(1)
    manager.runtime = object()
    manager.status = "ready"

    with pytest.raises(RuntimeUnavailable):
        asyncio.run(manager.ensure_ready())
    assert manager.status == "degraded"
    assert "tunnel lost" in manager.recovery_error
    assert manager.error is None

    asyncio.run(manager.ensure_ready())
    assert manager.status == "ready"
    assert manager.recovery_error is None


class ReadyColab:
    class Result:
        stdout = "FREEHOST_PID=123"

    def require_installed(self):
        return "0.8.1"

    def auth_state(self):
        return "authenticated"

    def ensure_session(self, name, gpu):
        from freehost.colab import Session

        return Session(name=name, reused=True)

    def hardware(self, name):
        from freehost.colab import Hardware

        return Hardware("Tesla T4", 15360, 0, None, None, None)

    def exec_shell(self, session, script, timeout=120.0):
        return self.Result()

    def upload(self, session, local_path, remote_path):
        pass

    def exec_python(self, session, code, timeout=120.0):
        return self.Result()


def test_cancelled_startup_closes_tunnel_and_remote(monkeypatch):
    import freehost.orchestrator as orch

    events = []

    class FakeTunnel:
        def __init__(self, **kwargs):
            pass

        def start(self):
            events.append("tunnel_start")

        def wait_for_port(self, timeout):
            events.append("wait_port")

        def stop(self):
            events.append("tunnel_stop")

    class FakeRemote:
        def __init__(self, **kwargs):
            pass

        async def close(self):
            events.append("remote_close")

    async def cancelled_wait(self, remote, timeout):
        raise asyncio.CancelledError()

    monkeypatch.setattr(orch, "SSHTunnel", FakeTunnel)
    monkeypatch.setattr(orch, "RemoteInference", FakeRemote)
    monkeypatch.setattr(ColabOrchestrator, "_wait_ready", cancelled_wait)

    orchestrator = ColabOrchestrator(Settings(), colab=ReadyColab())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(orchestrator.start())
    assert "tunnel_stop" in events
    assert "remote_close" in events
    assert orchestrator.deployment is None


def test_failed_startup_cleans_up(monkeypatch):
    import freehost.orchestrator as orch

    events = []

    class FakeTunnel:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def wait_for_port(self, timeout):
            pass

        def stop(self):
            events.append("tunnel_stop")

    class FakeRemote:
        def __init__(self, **kwargs):
            pass

        async def close(self):
            events.append("remote_close")

    async def failing_wait(self, remote, timeout):
        raise RuntimeUnavailable("model died")

    monkeypatch.setattr(orch, "SSHTunnel", FakeTunnel)
    monkeypatch.setattr(orch, "RemoteInference", FakeRemote)
    monkeypatch.setattr(ColabOrchestrator, "_wait_ready", failing_wait)

    orchestrator = ColabOrchestrator(Settings(), colab=ReadyColab())
    with pytest.raises(RuntimeUnavailable):
        asyncio.run(orchestrator.start())
    assert events == ["remote_close", "tunnel_stop"]
    assert orchestrator.deployment is None


def test_concurrent_recovery_restarts_tunnel_once():
    from freehost.colab import Hardware, Session
    from freehost.errors import TunnelError

    class FakeRemote:
        healthy = False

        async def health(self):
            if not self.healthy:
                raise TunnelError("down")
            return {"status": "ready", "model": "m", "device": "cuda", "model_load_s": 1}

    class FakeTunnel:
        starts = 0

        def __init__(self, remote):
            self.remote = remote

        def stop(self):
            self.remote.healthy = False

        def start(self):
            type(self).starts += 1
            self.remote.healthy = True

        def wait_for_port(self, timeout):
            pass

    remote = FakeRemote()
    tunnel = FakeTunnel(remote)
    orchestrator = ColabOrchestrator(Settings(), colab=ReadyColab())
    orchestrator.deployment = Deployment(
        session=Session(name="freehost", reused=True),
        hardware=Hardware(None, None, None, None, None, None),
        tunnel=tunnel,
        remote=remote,
    )

    async def scenario():
        return await asyncio.gather(orchestrator.ensure_ready(), orchestrator.ensure_ready())

    scenario_result = asyncio.run(scenario())
    assert len(scenario_result) == 2
    assert FakeTunnel.starts == 1


def test_reused_cpu_session_fails_fast_with_down_instructions():
    class CpuColab(ReadyColab):
        uploads = []

        def hardware(self, name):
            from freehost.colab import Hardware

            return Hardware(None, None, None, None, None, None)

        def upload(self, session, local_path, remote_path):
            type(self).uploads.append(remote_path)

    orchestrator = ColabOrchestrator(Settings(), colab=CpuColab())
    with pytest.raises(RuntimeUnavailable, match="freehost down"):
        asyncio.run(orchestrator.start())
    assert CpuColab.uploads == []


def test_manager_rejects_requests_before_provisioning_finishes():
    manager = RuntimeManager(Settings(runtime="colab"))
    manager.orchestrator = FailingOrchestrator()
    manager.status = "starting"

    with pytest.raises(RuntimeUnavailable) as raised:
        asyncio.run(manager.ensure_ready())
    assert "provisioning" in str(raised.value)
