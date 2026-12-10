from pathlib import Path

from freehost.config import Settings
from freehost.orchestrator import ColabOrchestrator, _BOOTSTRAP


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
