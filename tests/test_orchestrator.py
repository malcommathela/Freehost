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
    assert f"FREEHOST_CACHE_MAX_BYTES={settings.cache_max_bytes}" in env
    assert f"FREEHOST_DISK_RESERVE_BYTES={settings.disk_reserve_bytes}" in env


def test_bootstrap_sources_env_and_restarts_agent():
    assert "set -a" in _BOOTSTRAP
    assert ". /content/freehost/env" in _BOOTSTRAP
    assert "agent.pid" in _BOOTSTRAP
    assert "nohup python3 remote_agent.py" in _BOOTSTRAP
    assert "127.0.0.1" not in _BOOTSTRAP
    assert "bitsandbytes" in _BOOTSTRAP
    assert "FREEHOST_QUANTIZATION" in _BOOTSTRAP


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

        return Hardware("Tesla T4", 15360, 0, 12 * 1024**3, 100 * 1024**3, "3.12")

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


def test_preflight_failure_aborts_before_upload():
    class LowDiskColab(ReadyColab):
        uploads = []

        def hardware(self, name):
            from freehost.colab import Hardware

            return Hardware("Tesla T4", 15360, 0, 12 * 1024**3, 100, "3.12")

        def upload(self, session, local_path, remote_path):
            type(self).uploads.append(remote_path)

    orchestrator = ColabOrchestrator(Settings(), colab=LowDiskColab())
    with pytest.raises(RuntimeUnavailable, match="preflight failed"):
        asyncio.run(orchestrator.start())
    assert LowDiskColab.uploads == []


def _stub_tunnel_and_remote(monkeypatch):
    import freehost.orchestrator as orch

    class FakeTunnel:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def wait_for_port(self, timeout):
            pass

        def stop(self):
            pass

    class FakeRemote:
        def __init__(self, **kwargs):
            pass

        async def close(self):
            pass

    async def ok_wait(self, remote, timeout):
        return {"status": "ready"}

    monkeypatch.setattr(orch, "SSHTunnel", FakeTunnel)
    monkeypatch.setattr(orch, "RemoteInference", FakeRemote)
    monkeypatch.setattr(ColabOrchestrator, "_wait_ready", ok_wait)


def test_cached_snapshot_bypasses_cold_disk_requirement(monkeypatch):
    _stub_tunnel_and_remote(monkeypatch)

    class CachedColab(ReadyColab):
        def hardware(self, name):
            from freehost.colab import Hardware

            return Hardware("Tesla T4", 15360, 0, 12 * 1024**3, 3 * 1024**3, "3.12")

        def exec_python(self, session, code, timeout=120.0):
            class Result:
                stdout = "FREEHOST_CACHED=1"

            return Result()

    orchestrator = ColabOrchestrator(Settings(), colab=CachedColab())
    deployment = asyncio.run(orchestrator.start())
    assert deployment is not None


def test_reused_session_releases_previous_agent_before_hardware(monkeypatch):
    _stub_tunnel_and_remote(monkeypatch)
    events = []

    class OrderColab(ReadyColab):
        def exec_shell(self, session, script, timeout=120.0):
            events.append("release")
            return self.Result()

        def hardware(self, name):
            events.append("hardware")
            from freehost.colab import Hardware

            return Hardware("Tesla T4", 15360, 0, 12 * 1024**3, 100 * 1024**3, "3.12")

    orchestrator = ColabOrchestrator(Settings(), colab=OrderColab())
    asyncio.run(orchestrator.start())
    assert events.index("release") < events.index("hardware")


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


class ProbeOrchestrator:
    def __init__(self):
        self.mode = "ok"
        self.calls = 0
        self.recovering = False

    async def probe(self, timeout=3.0):
        self.calls += 1
        if self.mode == "fail":
            from freehost.errors import TunnelError

            raise TunnelError("remote unreachable")
        if self.mode == "slow":
            await asyncio.sleep(10)
        if self.mode == "loading":
            return {"status": "loading"}
        return {"status": "ready"}

    async def ensure_ready(self):
        return None

    async def stop(self):
        pass


def probe_manager(mode="ok"):
    manager = RuntimeManager(Settings(runtime="colab"))
    fake = ProbeOrchestrator()
    fake.mode = mode
    manager.orchestrator = fake
    manager.runtime = object()
    manager.status = "ready"
    return manager, fake


def test_readiness_probe_failure_clears_stale_ready_then_recovers():
    manager, fake = probe_manager("fail")
    snapshot = asyncio.run(manager.readiness())
    assert snapshot["status"] == "degraded"
    assert snapshot["ready"] is False
    assert "remote unreachable" in snapshot["recovery_error"]
    fake.mode = "ok"
    snapshot = asyncio.run(manager.readiness())
    assert snapshot["status"] == "ready"
    assert snapshot["ready"] is True
    assert snapshot["recovery_error"] is None


def test_readiness_remote_not_ready_payload_is_degraded():
    manager, _fake = probe_manager("loading")
    snapshot = asyncio.run(manager.readiness())
    assert snapshot["status"] == "degraded"
    assert snapshot["ready"] is False
    assert "loading" in snapshot["recovery_error"]


def test_readiness_probe_timeout_is_degraded():
    manager, _fake = probe_manager("slow")
    snapshot = asyncio.run(manager.readiness(timeout=0.1))
    assert snapshot["status"] == "degraded"
    assert "timed out" in snapshot["recovery_error"]


def test_readiness_during_recovery_reports_not_ready_without_probing():
    manager, fake = probe_manager()
    fake.recovering = True
    snapshot = asyncio.run(manager.readiness())
    assert snapshot["ready"] is False
    assert snapshot["recovering"] is True
    assert fake.calls == 0
    assert manager.status == "ready"


def test_readiness_while_starting_does_not_probe():
    manager, fake = probe_manager()
    manager.status = "starting"
    snapshot = asyncio.run(manager.readiness())
    assert snapshot["status"] == "starting"
    assert snapshot["ready"] is False
    assert fake.calls == 0


def test_concurrent_readiness_probes_are_serialized():
    manager, fake = probe_manager()

    async def scenario():
        return await asyncio.gather(
            manager.readiness(), manager.readiness(), manager.readiness()
        )

    results = asyncio.run(scenario())
    assert all(item["ready"] for item in results)
    assert fake.calls == 3


def test_readiness_cancellation_leaves_state_unchanged():
    manager, _fake = probe_manager("slow")

    async def scenario():
        task = asyncio.create_task(manager.readiness(timeout=30.0))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert manager.status == "ready"
    assert manager.recovery_error is None


def test_manager_rejects_when_starting_without_startup_task():
    manager = RuntimeManager(Settings(runtime="colab"))
    manager.orchestrator = FailingOrchestrator()
    manager.status = "starting"

    with pytest.raises(RuntimeUnavailable) as raised:
        asyncio.run(manager.ensure_ready())
    assert "provisioning" in str(raised.value)


class SlowOrchestrator:
    def __init__(self, *, fail=False):
        self.starts = 0
        self.fail = fail
        self.release = None
        self.cancelled = False

    async def start(self):
        self.starts += 1
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self.fail:
            raise RuntimeUnavailable("quota exhausted: no GPU available")
        remote = object()

        class Session:
            name = "freehost"

        class Hardware:
            def as_dict(self):
                return {"gpu": "Tesla T4"}

        return Deployment(session=Session(), hardware=Hardware(), tunnel=None, remote=remote)

    async def stop(self):
        pass

    async def ensure_ready(self):
        return None


def starting_manager(orchestrator):
    manager = RuntimeManager(Settings(runtime="colab"))
    manager.orchestrator = orchestrator
    return manager


def test_ensure_ready_waits_for_startup_success():
    async def scenario():
        fake = SlowOrchestrator()
        fake.release = asyncio.Event()
        manager = starting_manager(fake)
        manager.start_background()
        waiter = asyncio.create_task(manager.ensure_ready())
        await asyncio.sleep(0.05)
        assert not waiter.done()
        fake.release.set()
        runtime = await waiter
        assert runtime is fake.runtime if hasattr(fake, "runtime") else runtime is manager.runtime
        assert manager.status == "ready"
        assert fake.starts == 1

    asyncio.run(scenario())


def test_concurrent_waiters_share_one_startup():
    async def scenario():
        fake = SlowOrchestrator()
        fake.release = asyncio.Event()
        manager = starting_manager(fake)
        manager.start_background()
        manager.start_background()
        waiters = [asyncio.create_task(manager.ensure_ready()) for _ in range(3)]
        await asyncio.sleep(0.05)
        fake.release.set()
        results = await asyncio.gather(*waiters)
        assert len(results) == 3
        assert fake.starts == 1
        assert manager.status == "ready"

    asyncio.run(scenario())


def test_cancelling_one_waiter_does_not_cancel_shared_startup():
    async def scenario():
        fake = SlowOrchestrator()
        fake.release = asyncio.Event()
        manager = starting_manager(fake)
        manager.start_background()
        cancelled = asyncio.create_task(manager.ensure_ready())
        survivor = asyncio.create_task(manager.ensure_ready())
        await asyncio.sleep(0.05)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert not fake.cancelled
        assert not survivor.done()
        fake.release.set()
        await survivor
        assert manager.status == "ready"
        assert fake.starts == 1

    asyncio.run(scenario())


def test_failed_startup_surfaces_actual_error_to_waiters():
    async def scenario():
        fake = SlowOrchestrator(fail=True)
        fake.release = asyncio.Event()
        manager = starting_manager(fake)
        manager.start_background()
        waiter = asyncio.create_task(manager.ensure_ready())
        await asyncio.sleep(0.05)
        fake.release.set()
        with pytest.raises(RuntimeUnavailable, match="quota exhausted"):
            await waiter
        assert manager.status == "error"

    asyncio.run(scenario())


def test_phase_machine_accepts_startup_path_and_rejects_skips():
    from freehost.orchestrator import PHASE_TRANSITIONS, Phase

    orchestrator = ColabOrchestrator(Settings(), colab=ReadyColab())
    for phase in (
        Phase.STARTING,
        Phase.PROVISIONING,
        Phase.LAUNCHING_AGENT,
        Phase.TUNNELING,
        Phase.DOWNLOADING,
        Phase.LOADING,
        Phase.READY,
    ):
        orchestrator._set_phase(phase)
        assert orchestrator.phase is phase
    assert Phase.READY in PHASE_TRANSITIONS[Phase.LOADING]
    with pytest.raises(ValueError, match="invalid lifecycle transition"):
        orchestrator._set_phase(Phase.DOWNLOADING)
    orchestrator._set_phase(Phase.RECOVERING)
    orchestrator._enter_phase(Phase.READY)
    assert orchestrator.phase is Phase.READY


def test_failure_classification_distinguishes_categories():
    from freehost.errors import FailureCategory, TunnelError, classify_error

    assert classify_error(TunnelError("ssh died")) is FailureCategory.TUNNEL
    assert classify_error("CUDA out of memory") is FailureCategory.GPU_OOM
    assert classify_error(RuntimeUnavailable("colab login required")) is FailureCategory.AUTH
    assert classify_error("quota exhausted: no GPU available") is FailureCategory.QUOTA
    assert classify_error("remote model failed to load: bad weights") is FailureCategory.MODEL_LOAD
    assert classify_error("session has no GPU; run freehost down") is FailureCategory.GPU_UNAVAILABLE
    assert classify_error("readiness probe timed out after 4s") is FailureCategory.TIMEOUT
    assert classify_error("connection refused by peer") is FailureCategory.TRANSIENT


def _recovery_orchestrator(remote, tunnel, monkeypatch, **overrides):
    from freehost.colab import Hardware, Session
    from freehost.orchestrator import Deployment as _Deployment

    settings = Settings(recovery_backoff_seconds=0, **overrides)
    orchestrator = ColabOrchestrator(settings, colab=ReadyColab())
    orchestrator.deployment = _Deployment(
        session=Session(name="freehost", reused=True),
        hardware=Hardware(None, None, None, None, None, None),
        tunnel=tunnel,
        remote=remote,
    )
    return orchestrator


def test_cancelling_one_recovery_waiter_does_not_cancel_shared_recovery(monkeypatch):
    from freehost.errors import TunnelError
    from freehost.orchestrator import Phase

    class FakeRemote:
        async def health(self, timeout=10.0):
            raise TunnelError("tunnel down")

    class FakeTunnel:
        starts = 0

        def stop(self):
            pass

        def start(self):
            type(self).starts += 1

        def wait_for_port(self, timeout):
            pass

        def is_alive(self):
            return True

    release = asyncio.Event()
    wait_calls = 0

    async def fake_wait(remote, timeout):
        nonlocal wait_calls
        wait_calls += 1
        await release.wait()
        return {"status": "ready"}

    orchestrator = _recovery_orchestrator(FakeRemote(), FakeTunnel(), monkeypatch)
    orchestrator._wait_ready = fake_wait
    orchestrator._enter_phase(Phase.READY)

    async def scenario():
        cancelled = asyncio.create_task(orchestrator.ensure_ready())
        survivor = asyncio.create_task(orchestrator.ensure_ready())
        await asyncio.sleep(0.05)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert not survivor.done()
        assert orchestrator.recovering
        release.set()
        result = await survivor
        assert result is orchestrator.deployment

    asyncio.run(scenario())
    assert FakeTunnel.starts == 1
    assert wait_calls == 1
    assert not orchestrator.recovering


def test_recovery_relaunches_agent_after_tunnel_restart_fails(monkeypatch):
    from freehost.errors import TunnelError
    from freehost.orchestrator import Phase

    class FakeRemote:
        async def health(self, timeout=10.0):
            raise TunnelError("agent unreachable")

    class FakeTunnel:
        starts = 0
        stops = 0

        def stop(self):
            type(self).stops += 1

        def start(self):
            type(self).starts += 1

        def wait_for_port(self, timeout):
            pass

        def is_alive(self):
            return True

    calls = {"wait": 0, "launch": 0}

    async def fake_wait(remote, timeout):
        calls["wait"] += 1
        if calls["wait"] == 1:
            raise TunnelError("still unreachable after tunnel restart")
        return {"status": "ready"}

    orchestrator = _recovery_orchestrator(FakeRemote(), FakeTunnel(), monkeypatch, recovery_attempts=2)
    orchestrator._wait_ready = fake_wait

    def fake_launch(session):
        calls["launch"] += 1

    orchestrator._launch_agent = fake_launch
    orchestrator._enter_phase(Phase.READY)

    result = asyncio.run(orchestrator.ensure_ready())
    assert result is orchestrator.deployment
    assert calls == {"wait": 2, "launch": 1}
    assert FakeTunnel.starts == 2
    assert orchestrator.phase is Phase.READY
    assert orchestrator.recovery_attempts_used == 2


def test_recovery_exhaustion_is_bounded_and_reports_degraded(monkeypatch):
    from freehost.errors import TunnelError
    from freehost.orchestrator import Phase

    class FakeRemote:
        async def health(self, timeout=10.0):
            raise TunnelError("agent unreachable")

    class FakeTunnel:
        starts = 0

        def stop(self):
            pass

        def start(self):
            type(self).starts += 1

        def wait_for_port(self, timeout):
            pass

        def is_alive(self):
            return True

    async def always_fail(remote, timeout):
        raise TunnelError("never reachable")

    orchestrator = _recovery_orchestrator(FakeRemote(), FakeTunnel(), monkeypatch, recovery_attempts=2)
    orchestrator._wait_ready = always_fail
    orchestrator._launch_agent = lambda session: None
    orchestrator._enter_phase(Phase.READY)

    with pytest.raises(RuntimeUnavailable, match="could not be recovered after 2"):
        asyncio.run(orchestrator.ensure_ready())
    assert FakeTunnel.starts == 2
    assert orchestrator.recovery_attempts_used == 2
    assert orchestrator.phase is Phase.DEGRADED
    assert orchestrator.last_error_category.value == "tunnel"


def test_manager_retries_retryable_startup_failure_within_budget():
    from freehost.orchestrator import Deployment as _Deployment

    class TransientOrchestrator:
        def __init__(self):
            self.starts = 0
            self.recovering = False
            self.recovery_attempts_used = 0
            self.deployment = None

        async def start(self):
            self.starts += 1
            if self.starts == 1:
                from freehost.errors import TunnelError

                raise TunnelError("ssh tunnel exited")

            class Session:
                name = "freehost"

            class Hardware:
                def as_dict(self):
                    return {"gpu": "Tesla T4"}

            deployment = _Deployment(session=Session(), hardware=Hardware(), tunnel=None, remote=object())
            self.deployment = deployment
            return deployment

        async def ensure_ready(self):
            return None

        async def stop(self):
            pass

    async def scenario():
        manager = RuntimeManager(Settings(runtime="colab", recovery_attempts=3))
        fake = TransientOrchestrator()
        manager.orchestrator = fake
        manager.start_background()
        runtime = await manager.ensure_ready()
        assert runtime is manager.runtime
        assert fake.starts == 2
        assert manager.status == "ready"
        assert manager.startup_attempts == 2

    asyncio.run(scenario())


def test_manager_does_not_retry_permanent_startup_failure():
    class AuthOrchestrator:
        def __init__(self):
            self.starts = 0
            self.recovering = False
            self.recovery_attempts_used = 0
            self.deployment = None

        async def start(self):
            self.starts += 1
            raise RuntimeUnavailable("colab login required")

        async def ensure_ready(self):
            return None

        async def stop(self):
            pass

    async def scenario():
        manager = RuntimeManager(Settings(runtime="colab", recovery_attempts=3))
        fake = AuthOrchestrator()
        manager.orchestrator = fake
        manager.start_background()
        with pytest.raises(RuntimeUnavailable, match="colab login required"):
            await manager.ensure_ready()
        assert fake.starts == 1
        assert manager.status == "error"

    asyncio.run(scenario())


def test_cancelled_startup_task_reports_cancellation():
    async def scenario():
        fake = SlowOrchestrator()
        fake.release = asyncio.Event()
        manager = starting_manager(fake)
        manager.start_background()
        waiter = asyncio.create_task(manager.ensure_ready())
        await asyncio.sleep(0.05)
        await manager.close()
        with pytest.raises(RuntimeUnavailable, match="cancelled"):
            await waiter
        assert fake.cancelled

    asyncio.run(scenario())
