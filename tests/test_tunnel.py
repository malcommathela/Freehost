import pytest

from freehost.errors import TunnelError
from freehost.tunnel import SSHTunnel


def make_tunnel(tmp_path, **kwargs):
    key = tmp_path / "id_ed25519"
    key.write_text("private")
    return SSHTunnel(
        session="freehost",
        local_port=18080,
        remote_port=18080,
        ssh_key=key,
        colab_bin="/home/vlad/.local/bin/colab",
        **kwargs,
    )


def test_command_forwards_only_loopback_over_colab_proxy(tmp_path):
    command = make_tunnel(tmp_path).command()
    assert "-L" in command
    assert "127.0.0.1:18080:127.0.0.1:18080" in command
    assert "-N" in command
    proxy = next(arg for arg in command if arg.startswith("ProxyCommand="))
    assert "--proxy-mode" in proxy
    assert "-s freehost" in proxy
    assert "root@colab-runtime" in command
    assert not any("token" in arg.lower() for arg in command)


def test_missing_key_is_actionable(tmp_path):
    tunnel = make_tunnel(tmp_path)
    tunnel.ssh_key = tmp_path / "missing"
    with pytest.raises(TunnelError, match="ssh-keygen"):
        tunnel.start()


class FakeProcess:
    def __init__(self):
        self.terminated = False
        self.killed = False

    def poll(self):
        return 0 if (self.terminated or self.killed) else None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0

    stderr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def test_stop_terminates_tunnel_process(tmp_path):
    tunnel = make_tunnel(tmp_path)
    process = FakeProcess()
    tunnel.process = process
    assert tunnel.is_alive()
    tunnel.stop()
    assert process.terminated
    assert tunnel.process is None
