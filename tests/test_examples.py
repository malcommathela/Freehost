import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "qwen2.5-3b-instruct"
SECRET = "example-secret-key-0123456789abcdef"


def test_opencode_examples_default_to_qwen25_3b():
    for name in ("opencode.v1.jsonc", "opencode.v2.jsonc"):
        data = json.loads((ROOT / "examples" / name).read_text())
        assert data["model"] == f"freehost/{DEFAULT_MODEL_ID}"
        provider = data.get("provider", data.get("providers"))["freehost"]
        assert DEFAULT_MODEL_ID in provider["models"]
        assert "qwen2.5-1.5b-instruct" in provider["models"]


def test_env_example_defaults_to_qwen25_3b():
    text = (ROOT / ".env.example").read_text()
    assert f"FREEHOST_MODEL_ID={DEFAULT_MODEL_ID}" in text
    assert "FREEHOST_MODEL=Qwen/Qwen2.5-3B-Instruct" in text


def test_measure_stream_defaults_to_qwen25_3b():
    text = (ROOT / "scripts" / "measure_stream.py").read_text()
    assert f'default="{DEFAULT_MODEL_ID}"' in text


def test_remote_agent_fallback_is_qwen25_3b():
    text = (ROOT / "src" / "freehost" / "remote_agent.py").read_text()
    assert 'os.getenv("FREEHOST_MODEL", "Qwen/Qwen2.5-3B-Instruct")' in text


def test_readme_documents_qwen25_3b_default_and_lightweight_opt_in():
    text = (ROOT / "README.md").read_text()
    assert "| `FREEHOST_MODEL_ID` | `qwen2.5-3b-instruct` |" in text
    assert "| `FREEHOST_MODEL` | `Qwen/Qwen2.5-3B-Instruct` |" in text
    assert "qwen2.5-1.5b-instruct" in text


def test_no_hardcoded_placeholder_token_in_examples():
    for path in (ROOT / "examples").iterdir():
        assert "freehost-local" not in path.read_text(), path.name


def run_claude_env(tmp_path, key_text):
    if os.name == "nt":
        pytest.skip("POSIX shell example runs in WSL/Linux/macOS, not native Windows")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    home = tmp_path / "home"
    if key_text is not None:
        key_dir = home / ".config" / "freehost"
        key_dir.mkdir(parents=True)
        (key_dir / "api-key").write_text(key_text)
    env = dict(os.environ)
    env["HOME"] = str(home)
    script = (
        '. "$1" && printf "%s|%s|%s" "$ANTHROPIC_AUTH_TOKEN" "$ANTHROPIC_MODEL" '
        '"$ANTHROPIC_SMALL_FAST_MODEL"'
    )
    return subprocess.run(
        [bash, "-c", script, "bash", str(ROOT / "examples" / "claude-code.env")],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def test_claude_example_reads_generated_key_without_printing_it(tmp_path):
    result = run_claude_env(tmp_path, SECRET + "\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{SECRET}|{DEFAULT_MODEL_ID}|{DEFAULT_MODEL_ID}"
    assert SECRET not in result.stderr


def test_claude_example_fails_clearly_when_key_missing(tmp_path):
    result = run_claude_env(tmp_path, None)
    assert result.returncode != 0
    assert "api-key" in result.stderr
    assert "freehost setup" in result.stderr
    assert SECRET not in result.stdout


def test_claude_example_fails_clearly_when_key_empty(tmp_path):
    result = run_claude_env(tmp_path, "  \n")
    assert result.returncode != 0
    assert "empty" in result.stderr
    assert SECRET not in result.stdout
