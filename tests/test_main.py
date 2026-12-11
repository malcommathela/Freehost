import json
import os
import stat

import pytest

from freehost import main
from freehost.config import Settings
from freehost.errors import ColabNotInstalled


def test_loopback_hosts_allowed():
    for host in ("127.0.0.1", "localhost", "::1"):
        main.ensure_loopback(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "example.com"])
def test_non_loopback_bind_refused(host):
    with pytest.raises(SystemExit, match="refuses to bind"):
        main.ensure_loopback(host)


def test_no_subcommand_starts_server(monkeypatch):
    seen = {}

    def fake_run(target, host=None, port=None, **kwargs):
        seen["target"] = target
        seen["host"] = host
        seen["port"] = port

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["freehost"])
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.setenv("FREEHOST_HOST", "127.0.0.1")
    main.run()
    assert seen == {"target": "freehost.api:app", "host": "127.0.0.1", "port": 8787}


def test_serve_flag_overrides_host_and_port(monkeypatch):
    seen = {}

    def fake_run(target, host=None, port=None, **kwargs):
        seen["host"] = host
        seen["port"] = port

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["freehost", "serve", "--port", "9999"])
    monkeypatch.delenv("FREEHOST_API_KEY", raising=False)
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.setenv("FREEHOST_HOST", "127.0.0.1")
    main.run()
    assert seen == {"host": "127.0.0.1", "port": 9999}


def test_start_alias_starts_server(monkeypatch, tmp_path):
    seen = {}

    def fake_run(target, host=None, port=None, **kwargs):
        seen["host"] = host

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["freehost", "start"])
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    main.run()
    assert seen["host"] == "127.0.0.1"


def test_stop_alias_stops_session(monkeypatch, capsys):
    class FakeColab:
        stopped = None

        def __init__(self, binary):
            pass

        def stop(self, name):
            FakeColab.stopped = name
            return True

    monkeypatch.setattr(main, "ColabCLI", FakeColab)
    monkeypatch.setattr("sys.argv", ["freehost", "stop"])
    main.run()
    assert FakeColab.stopped == "freehost"
    assert "Stopped Colab session" in capsys.readouterr().out


def test_models_command_lists_consumer_models(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["freehost", "models"])
    main.run()
    out = capsys.readouterr().out
    assert "qwen3-4b-instruct-2507" in out
    assert "qwen2.5-coder-3b-instruct" in out
    assert "Qwen/Qwen3-4B-Instruct-2507" in out
    assert "fp16" in out
    assert "ARTIFACT" in out
    assert "measured-vram" in out


def test_doctor_reports_model_requirements_without_download(monkeypatch, tmp_path, capsys):
    settings = doctor_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "ColabCLI", FakeColabOk)
    assert main.run_doctor(settings) == 0
    out = capsys.readouterr().out
    assert "requires" in out
    assert "artifact" in out
    assert "cache budget" in out


class FakeCacheColab:
    seen_code = ""

    def __init__(self, binary):
        pass

    def exec_python(self, session, code, timeout=120.0):
        FakeCacheColab.seen_code = code

        class Result:
            stdout = (
                'FREEHOST_CACHE_JSON={"deleted": ["org/old"], "freed_bytes": 2048, '
                '"cache_bytes": 4096, "cache_max_bytes": 1000, '
                '"disk_free_bytes": 5000, "protected_repo": "org/active", "models": []}'
            )

        return Result()


def test_cache_prune_command_parses_remote_result(monkeypatch, capsys):
    monkeypatch.setattr(main, "ColabCLI", FakeCacheColab)
    settings = Settings(model="org/active")
    assert main.run_cache(settings, "prune") == 0
    out = capsys.readouterr().out
    assert "org/old" in out
    assert "org/active" in out
    assert "prune_cache" in FakeCacheColab.seen_code
    assert "active_repo=remote_agent.MODEL" in FakeCacheColab.seen_code
    assert f"max_bytes={Settings().cache_max_bytes}" in FakeCacheColab.seen_code
    assert "settings.model" not in FakeCacheColab.seen_code
    assert "org/active" not in FakeCacheColab.seen_code


def test_cache_prune_refusal_returns_nonzero(monkeypatch, capsys):
    class RefusingColab:
        def __init__(self, binary):
            pass

        def exec_python(self, session, code, timeout=120.0):
            class Result:
                stdout = (
                    'FREEHOST_CACHE_JSON={"deleted": [], "error": "refusing to prune '
                    'unverified cache root", "protected_repo": "org/active"}'
                )

            return Result()

    monkeypatch.setattr(main, "ColabCLI", RefusingColab)
    assert main.run_cache(Settings(model="org/active"), "prune") == 1
    assert "refused" in capsys.readouterr().out


def test_ensure_api_key_creates_private_reused_file(monkeypatch, tmp_path):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    first = main.ensure_api_key()
    second = main.ensure_api_key()
    assert first == second
    assert len(first) >= 32
    path = tmp_path / "api-key"
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


class FakeColabOk:
    def __init__(self, binary):
        pass

    def require_installed(self):
        return "0.8.1"

    def auth_state(self):
        return "authenticated"


def doctor_settings(monkeypatch, tmp_path):
    key = tmp_path / "id_ed25519"
    key.write_text("private")
    monkeypatch.setenv("FREEHOST_SSH_KEY", str(key))
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("FREEHOST_RUNTIME", "colab")
    return Settings.from_env()


def test_doctor_passes_with_fake_colab(monkeypatch, tmp_path, capsys):
    settings = doctor_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "ColabCLI", FakeColabOk)
    assert main.run_doctor(settings) == 0
    out = capsys.readouterr().out
    assert "[OK] Colab CLI 0.8.1" in out


def test_doctor_fails_without_colab_cli(monkeypatch, tmp_path, capsys):
    settings = doctor_settings(monkeypatch, tmp_path)

    class Missing:
        def __init__(self, binary):
            pass

        def require_installed(self):
            raise ColabNotInstalled("missing")

    monkeypatch.setattr(main, "ColabCLI", Missing)
    assert main.run_doctor(settings) == 1
    assert "uv tool install google-colab-cli" in capsys.readouterr().out


def test_configure_opencode_merges_preserves_and_backs_up(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    target = config_dir / "opencode.jsonc"
    seed = {"theme": "dark", "provider": {"other": {"npm": "x"}}}
    target.write_text(json.dumps(seed))
    settings = Settings()

    main.configure_opencode(settings, config_dir, "qwen3-4b-instruct-2507")

    data = json.loads(target.read_text())
    assert data["theme"] == "dark"
    assert data["provider"]["other"] == {"npm": "x"}
    assert data["model"] == "freehost/qwen3-4b-instruct-2507"
    models = data["provider"]["freehost"]["models"]
    assert set(models) == {"qwen3-4b-instruct-2507", "qwen2.5-coder-3b-instruct"}
    assert models["qwen3-4b-instruct-2507"]["limit"] == {"context": 32768, "output": 2048}
    backup = config_dir / "opencode.jsonc.freehost.bak"
    assert json.loads(backup.read_text()) == seed

    after_first = target.read_bytes()
    main.configure_opencode(settings, config_dir, "qwen3-4b-instruct-2507")
    assert target.read_bytes() == after_first
    assert json.loads(backup.read_text()) == seed


def test_configure_opencode_detects_v2_providers(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    (config_dir / "opencode.jsonc").write_text(json.dumps({"providers": {"keep": {}}}))
    main.configure_opencode(Settings(), config_dir, None)
    data = json.loads((config_dir / "opencode.jsonc").read_text())
    assert data["providers"]["keep"] == {}
    assert data["providers"]["freehost"]["compatibility"] == {"maxTokensField": "max_tokens"}
    assert "model" not in data


def test_configure_opencode_refuses_unparseable_config(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    target = config_dir / "opencode.jsonc"
    target.write_text("{ not json")
    with pytest.raises(SystemExit, match="refusing to modify"):
        main.configure_opencode(Settings(), config_dir, None)
    assert target.read_text() == "{ not json"


def test_configure_claude_merges_env_and_preserves_settings(tmp_path):
    config_dir = tmp_path / "claude"
    config_dir.mkdir()
    target = config_dir / "settings.json"
    target.write_text(json.dumps({"env": {"OTHER": "keep"}, "theme": "dark"}))
    main.configure_claude(Settings(), config_dir, "qwen2.5-coder-3b-instruct", "secret-key-value")
    data = json.loads(target.read_text())
    assert data["theme"] == "dark"
    assert data["env"]["OTHER"] == "keep"
    assert data["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert data["env"]["ANTHROPIC_AUTH_TOKEN"] == "secret-key-value"
    assert data["env"]["ANTHROPIC_MODEL"] == "qwen2.5-coder-3b-instruct"


def test_setup_checks_selected_model_not_env_model(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen3-4b-instruct-2507")
    monkeypatch.setenv("FREEHOST_CACHE_MAX_BYTES", str(7 * 1024**3))
    settings = doctor_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "ColabCLI", FakeColabOk)
    oc_dir = tmp_path / "oc2"
    cl_dir = tmp_path / "cl2"
    monkeypatch.setattr(
        "sys.argv",
        [
            "freehost", "setup",
            "--model", "qwen2.5-coder-3b-instruct",
            "--no-opencode", "--no-claude",
            "--opencode-config-dir", str(oc_dir),
            "--claude-config-dir", str(cl_dir),
        ],
    )
    with pytest.raises(SystemExit) as raised:
        main.run()
    assert raised.value.code == 0
    out = capsys.readouterr().out
    assert "smaller than" not in out
    assert "qwen2.5-coder-3b-instruct" in out


def test_setup_writes_configs_without_printing_key(monkeypatch, tmp_path, capsys):
    settings = doctor_settings(monkeypatch, tmp_path)
    assert settings is not None
    monkeypatch.setattr(main, "ColabCLI", FakeColabOk)
    oc_dir = tmp_path / "oc"
    cl_dir = tmp_path / "cl"
    monkeypatch.setattr(
        "sys.argv",
        [
            "freehost", "setup",
            "--model", "qwen2.5-coder-3b-instruct",
            "--opencode-config-dir", str(oc_dir),
            "--claude-config-dir", str(cl_dir),
        ],
    )
    with pytest.raises(SystemExit) as raised:
        main.run()
    assert raised.value.code == 0
    out = capsys.readouterr().out
    key = (tmp_path / "api-key").read_text()
    assert key not in out
    oc_data = json.loads((oc_dir / "opencode.jsonc").read_text())
    assert oc_data["model"] == "freehost/qwen2.5-coder-3b-instruct"
    cl_data = json.loads((cl_dir / "settings.json").read_text())
    assert cl_data["env"]["ANTHROPIC_MODEL"] == "qwen2.5-coder-3b-instruct"
    assert cl_data["env"]["ANTHROPIC_AUTH_TOKEN"] == key


def test_setup_fails_before_writing_when_colab_missing(monkeypatch, tmp_path):
    doctor_settings(monkeypatch, tmp_path)

    class Missing:
        def __init__(self, binary):
            pass

        def require_installed(self):
            raise ColabNotInstalled("missing")

    monkeypatch.setattr(main, "ColabCLI", Missing)
    oc_dir = tmp_path / "oc"
    monkeypatch.setattr(
        "sys.argv",
        ["freehost", "setup", "--opencode-config-dir", str(oc_dir), "--claude-config-dir", str(tmp_path / "cl")],
    )
    with pytest.raises(SystemExit) as raised:
        main.run()
    assert raised.value.code == 1
    assert not (oc_dir / "opencode.jsonc").exists()
    assert not (tmp_path / "api-key").exists()


def test_start_loads_api_key_file_into_env(monkeypatch, tmp_path):
    config_dir = tmp_path
    (config_dir / "api-key").write_text("file-key-0123456789abcdef")
    seen = {}

    def fake_run(target, host=None, port=None, **kwargs):
        seen["env_key"] = os.environ.get("FREEHOST_API_KEY")

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["freehost", "start"])
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(config_dir))
    monkeypatch.delenv("FREEHOST_API_KEY", raising=False)
    main.run()
    assert seen["env_key"] == "file-key-0123456789abcdef"
