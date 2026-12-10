from __future__ import annotations

from collections import deque
from pathlib import Path
import shlex
import socket
import subprocess
import threading
import time
from typing import Deque, Sequence

from .errors import TunnelError
from .colab import redact


class SSHTunnel:
    """Loopback-only SSH port forward carried over Colab's WebSocket bridge.

    `colab ssh --proxy-mode` is an OpenSSH ProxyCommand that tunnels SSH over
    the same authenticated WebSocket used by the CLI. The SSH server inside the
    runtime then provides a local port forward, so the inference port never
    needs a public URL.
    """

    def __init__(
        self,
        *,
        session: str,
        local_port: int,
        remote_port: int,
        ssh_key: str | Path,
        colab_bin: str = "colab",
        ssh_bin: str = "ssh",
        host: str = "root@colab-runtime",
    ) -> None:
        self.session = session
        self.local_port = local_port
        self.remote_port = remote_port
        self.ssh_key = Path(ssh_key).expanduser()
        self.colab_bin = colab_bin
        self.ssh_bin = ssh_bin
        self.host = host
        self.process: subprocess.Popen[bytes] | None = None
        self._stderr: Deque[str] = deque(maxlen=40)
        self._reader: threading.Thread | None = None

    def command(self) -> list[str]:
        proxy = shlex.join(
            [self.colab_bin, "ssh", "--proxy-mode", "-s", self.session]
        )
        return [
            self.ssh_bin,
            "-N",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            f"ProxyCommand={proxy}",
            "-i",
            str(self.ssh_key),
            "-L",
            f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}",
            self.host,
        ]

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        if not self.ssh_key.exists():
            raise TunnelError(
                f"SSH key not found at {self.ssh_key}. Generate one with "
                "`ssh-keygen -t ed25519` in WSL2; Colab's SSH endpoint rejects RSA keys."
            )
        self._stderr.clear()
        try:
            self.process = subprocess.Popen(
                self.command(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise TunnelError(
                "The local `ssh` client is required, but was not found in WSL2."
            ) from exc
        self._reader = threading.Thread(
            target=self._drain_stderr, args=(self.process,), daemon=True
        )
        self._reader.start()

    def _drain_stderr(self, process: subprocess.Popen[bytes]) -> None:
        assert process.stderr is not None
        for raw in process.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr.append(redact(line))

    def is_alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def diagnostics(self) -> str:
        return " | ".join(list(self._stderr)[-5:])

    def wait_for_port(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.is_alive():
                detail = self.diagnostics()
                raise TunnelError(
                    "SSH tunnel exited before the forwarded port was ready."
                    + (f" Details: {detail}" if detail else "")
                )
            try:
                with socket.create_connection(
                    ("127.0.0.1", self.local_port), timeout=1.0
                ):
                    return
            except OSError:
                time.sleep(0.4)
        detail = self.diagnostics()
        raise TunnelError(
            f"SSH tunnel did not expose 127.0.0.1:{self.local_port} within "
            f"{timeout:.0f}s."
            + (f" Details: {detail}" if detail else "")
        )

    def stop(self) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        self.process = None
        if self._reader is not None:
            self._reader.join(timeout=2)
            self._reader = None

    def __enter__(self) -> "SSHTunnel":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
