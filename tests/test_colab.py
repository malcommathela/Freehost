import pytest

from freehost.colab import ColabCLI, CommandResult, Hardware, redact
from freehost.errors import (
    ColabAuthRequired,
    ColabCommandError,
    ColabQuotaExceeded,
)


class FakeRunner:
    def __init__(self, responses):
        self.responses = responses
        self.calls: list[tuple[str, ...]] = []

    def run(self, args, *, timeout):
        self.calls.append(tuple(args))
        key = tuple(args[1:])
        result = self.responses.get(key, CommandResult(tuple(args), 0))
        if callable(result):
            result = result()
        return result


def test_version_and_missing_binary():
    runner = FakeRunner({("version",): CommandResult(("colab", "version"), 0, "Version: 0.8.1")})
    cli = ColabCLI(runner=runner)
    assert cli.version() == "0.8.1"
    assert cli.require_installed() == "0.8.1"


def test_auth_state_authenticated_and_required():
    runner = FakeRunner({("sessions",): CommandResult(("colab", "sessions"), 0, "No active sessions.")})
    assert ColabCLI(runner=runner).auth_state() == "authenticated"

    required = CommandResult(
        ("colab", "sessions"),
        1,
        "",
        "To authorize colab-cli, visit this URL in any browser",
    )
    with pytest.raises(ColabAuthRequired):
        ColabCLI(runner=FakeRunner({("sessions",): required})).auth_state()


def test_ensure_session_reuses_existing_session():
    runner = FakeRunner(
        {
            ("status", "-s", "freehost"): CommandResult(("colab", "status"), 0, "ready"),
        }
    )
    session = ColabCLI(runner=runner).ensure_session("freehost", "T4")
    assert session.reused is True
    assert ("colab", "new", "-s", "freehost", "--gpu", "T4") not in runner.calls


def test_ensure_session_creates_gpu_session():
    runner = FakeRunner(
        {
            ("status", "-s", "freehost"): CommandResult(("colab", "status"), 2, "", "not found"),
            ("new", "-s", "freehost", "--gpu", "T4"): CommandResult(("colab", "new"), 0, "created"),
        }
    )
    session = ColabCLI(runner=runner).ensure_session("freehost", "T4")
    assert session.reused is False
    assert ("colab", "new", "-s", "freehost", "--gpu", "T4") in runner.calls


def test_quota_failure_is_classified():
    runner = FakeRunner(
        {
            ("status", "-s", "freehost"): CommandResult(("colab", "status"), 2, "", "not found"),
            ("new", "-s", "freehost", "--gpu", "T4"): CommandResult(
                ("colab", "new"), 1, "", "You have exhausted your compute units"
            ),
        }
    )
    with pytest.raises(ColabQuotaExceeded):
        ColabCLI(runner=runner).ensure_session("freehost", "T4")


def test_hardware_report_parses_actual_values():
    body = """
FREEHOST_HW_BEGIN
Tesla T4, 15360, 0
FREEHOST_RAM_BYTES=13335544832
FREEHOST_DISK_FREE_BYTES=78123456789
FREEHOST_PYTHON=3.12.3
FREEHOST_HW_END
"""
    runner = FakeRunner(
        {
            ("ssh", "-s", "freehost", "--", "bash", "-lc", runner_script()): CommandResult(
                ("colab", "ssh"), 0, body
            ),
        }
    )
    hardware = ColabCLI(runner=runner).hardware("freehost")
    assert isinstance(hardware, Hardware)
    assert hardware.gpu_name == "Tesla T4"
    assert hardware.vram_total_mb == 15360
    assert hardware.ram_bytes == 13335544832
    assert hardware.disk_free_bytes == 78123456789


def test_hardware_report_without_gpu_is_not_fabricated():
    body = """
FREEHOST_HW_BEGIN
FREEHOST_NO_GPU
FREEHOST_RAM_BYTES=13335544832
FREEHOST_HW_END
"""
    runner = FakeRunner(
        {
            ("ssh", "-s", "freehost", "--", "bash", "-lc", runner_script()): CommandResult(
                ("colab", "ssh"), 0, body
            ),
        }
    )
    hardware = ColabCLI(runner=runner).hardware("freehost")
    assert hardware.gpu_name is None
    assert hardware.vram_total_mb is None


def test_redact_hides_tokens_and_authorization():
    text = "GET /x?token=abc123&code=zzz Authorization: Bearer secret"
    cleaned = redact(text)
    assert "abc123" not in cleaned
    assert "secret" not in cleaned
    assert "<redacted>" in cleaned


def runner_script() -> str:
    from freehost.colab import _HARDWARE_SCRIPT

    return _HARDWARE_SCRIPT


def test_exec_failure_surfaces_actionable_error():
    runner = FakeRunner(
        {
            ("ssh", "-s", "freehost", "--", "bash", "-lc", "false"): CommandResult(
                ("colab", "ssh"), 255, "", "Connection refused"
            )
        }
    )
    with pytest.raises(ColabCommandError) as raised:
        ColabCLI(runner=runner).exec_shell("freehost", "false")
    assert "Connection refused" in str(raised.value)


class AnyRunner:
    def __init__(self):
        self.calls = []

    def run(self, args, *, timeout):
        self.calls.append(tuple(args))
        return CommandResult(tuple(args), 0, "remote output")


def test_exec_python_uses_kernel_instead_of_an_extra_ssh_session():
    runner = AnyRunner()
    result = ColabCLI(runner=runner).exec_python("freehost", "print('hello')")
    assert result.stdout == "remote output"
    assert runner.calls[0][1] == "exec"
    assert "-s" in runner.calls[0] and "freehost" in runner.calls[0]
    assert "-f" in runner.calls[0]
