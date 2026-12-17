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
    monkeypatch.delenv("FREEHOST_API_KEY", raising=False)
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


TEST_KEY = "test-api-key-0123456789abcdef"


def test_configure_opencode_merges_preserves_and_backs_up(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    target = config_dir / "opencode.jsonc"
    seed = {"theme": "dark", "provider": {"other": {"npm": "x"}}}
    target.write_text(json.dumps(seed))
    settings = Settings()

    main.configure_opencode(settings, config_dir, "qwen3-4b-instruct-2507", api_key=TEST_KEY)

    data = json.loads(target.read_text())
    assert data["theme"] == "dark"
    assert data["provider"]["other"] == {"npm": "x"}
    assert data["model"] == "freehost/qwen3-4b-instruct-2507"
    models = data["provider"]["freehost"]["models"]
    assert set(models) == set(main.OPENCODE_MODELS)
    assert models["qwen3-4b-instruct-2507"]["limit"] == {"context": 32768, "output": 2048}
    assert data["provider"]["freehost"]["options"]["apiKey"] == "{file:freehost-api-key}"
    assert TEST_KEY not in target.read_text()
    assert (config_dir / "freehost-api-key").read_text() == TEST_KEY
    backup = config_dir / "opencode.jsonc.freehost.bak"
    assert json.loads(backup.read_text()) == seed

    after_first = target.read_bytes()
    main.configure_opencode(settings, config_dir, "qwen3-4b-instruct-2507", api_key=TEST_KEY)
    assert target.read_bytes() == after_first
    assert (config_dir / "freehost-api-key").read_text() == TEST_KEY
    assert json.loads(backup.read_text()) == seed


def test_configure_opencode_detects_v2_providers(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    (config_dir / "opencode.jsonc").write_text(json.dumps({"providers": {"keep": {}}}))
    main.configure_opencode(Settings(), config_dir, None, api_key=TEST_KEY)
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
        main.configure_opencode(Settings(), config_dir, None, api_key=TEST_KEY)
    assert target.read_text() == "{ not json"
    assert not (config_dir / "freehost-api-key").exists()


def test_configure_opencode_fresh_config_defaults_to_v2(tmp_path):
    config_dir = tmp_path / "opencode"
    main.configure_opencode(Settings(), config_dir, "qwen2.5-3b-instruct", api_key=TEST_KEY)
    data = json.loads((config_dir / "opencode.jsonc").read_text())
    assert data["$schema"] == "https://opencode.ai/config.json"
    assert "provider" not in data
    provider = data["providers"]["freehost"]
    assert provider["package"] == "@opencode/ai/providers/openai-compatible"
    assert provider["settings"] == {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "{file:freehost-api-key}",
    }
    from freehost.config import MODEL_PROFILES

    assert set(provider["models"]) == set(MODEL_PROFILES)
    for model_id, profile in MODEL_PROFILES.items():
        entry = provider["models"][model_id]
        assert entry["limit"] == {"context": profile.context_tokens, "output": profile.output_tokens}
        assert entry["capabilities"] == {
            "tools": True,
            "input": ["text"],
            "output": ["text"],
            "temperature": True,
        }
    assert data["model"] == "freehost/qwen2.5-3b-instruct"


def test_configure_opencode_explicit_version_overrides_detection(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    (config_dir / "opencode.jsonc").write_text(json.dumps({"provider": {"keep": {}}}))
    main.configure_opencode(Settings(), config_dir, None, api_key=TEST_KEY, version=2)
    data = json.loads((config_dir / "opencode.jsonc").read_text())
    assert data["provider"]["keep"] == {}
    assert "freehost" in data["providers"]

    v1_dir = tmp_path / "v1"
    main.configure_opencode(Settings(), v1_dir, None, api_key=TEST_KEY, version=1)
    v1_data = json.loads((v1_dir / "opencode.jsonc").read_text())
    assert "providers" not in v1_data
    assert v1_data["provider"]["freehost"]["npm"] == "@ai-sdk/openai-compatible"
    assert v1_data["provider"]["freehost"]["options"]["apiKey"] == "{file:freehost-api-key}"
    entry = v1_data["provider"]["freehost"]["models"]["qwen2.5-3b-instruct-bnb4"]
    assert entry["tool_call"] is True
    assert entry["limit"] == {"context": 32768, "output": 2048}


def test_configure_opencode_both_shapes_prefers_v2(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    (config_dir / "opencode.jsonc").write_text(
        json.dumps({"provider": {"keep-v1": {}}, "providers": {"keep-v2": {}}})
    )
    main.configure_opencode(Settings(), config_dir, None, api_key=TEST_KEY)
    data = json.loads((config_dir / "opencode.jsonc").read_text())
    assert data["provider"]["keep-v1"] == {}
    assert data["providers"]["keep-v2"] == {}
    assert "freehost" in data["providers"]


def test_configure_opencode_without_key_refuses_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path / "freehost"))
    config_dir = tmp_path / "opencode"
    with pytest.raises(SystemExit, match="without a FreeHost API key"):
        main.configure_opencode(Settings(), config_dir, None)
    assert not (config_dir / "opencode.jsonc").exists()
    assert not (config_dir / "freehost-api-key").exists()


def test_configure_opencode_uses_settings_key_and_normalizes_localhost(tmp_path):
    config_dir = tmp_path / "opencode"
    settings = Settings(host="localhost", api_key=TEST_KEY)
    main.configure_opencode(settings, config_dir, None)
    data = json.loads((config_dir / "opencode.jsonc").read_text())
    assert data["providers"]["freehost"]["settings"]["baseURL"] == "http://127.0.0.1:8787/v1"
    assert (config_dir / "freehost-api-key").read_text() == TEST_KEY


def test_configure_opencode_prefers_server_env_key_over_generated_key(tmp_path):
    config_dir = tmp_path / "opencode"
    settings = Settings(api_key="env-key-0123456789abcdef")
    main.configure_opencode(settings, config_dir, None, api_key="generated-key-0123456789")
    assert (config_dir / "freehost-api-key").read_text() == "env-key-0123456789abcdef"


def test_write_opencode_api_key_tightens_permissions_on_unchanged_file(tmp_path):
    config_dir = tmp_path / "opencode"
    config_dir.mkdir()
    target = config_dir / "freehost-api-key"
    target.write_text(TEST_KEY)
    if os.name == "posix":
        os.chmod(target, 0o644)
    main.write_opencode_api_key(config_dir, TEST_KEY)
    assert target.read_text() == TEST_KEY
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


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
    groups = data["hooks"]["UserPromptSubmit"]
    assert len(groups) == 1
    handler = groups[0]["hooks"][0]
    assert handler["command"] == main.CLAUDE_HOOK_COMMAND
    assert handler["timeout"] >= 900
    main.configure_claude(Settings(), config_dir, "qwen2.5-coder-3b-instruct", "secret-key-value")
    data = json.loads(target.read_text())
    assert len(data["hooks"]["UserPromptSubmit"]) == 1


def test_configure_claude_without_startup_hook_removes_previous(tmp_path):
    config_dir = tmp_path / "claude"
    config_dir.mkdir()
    main.configure_claude(Settings(), config_dir, "qwen2.5-3b-instruct", "secret-key-value")
    main.configure_claude(
        Settings(), config_dir, "qwen2.5-3b-instruct", "secret-key-value",
        install_startup_hook=False,
    )
    data = json.loads((config_dir / "settings.json").read_text())
    assert data["hooks"]["UserPromptSubmit"] == []


def test_claude_hook_applies_only_for_freehost_base_url(monkeypatch):
    settings = Settings(host="127.0.0.1", port=8787)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8787")
    assert main.claude_hook_applies(settings)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8787")
    assert main.claude_hook_applies(settings)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    assert not main.claude_hook_applies(settings)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    assert not main.claude_hook_applies(settings)


def test_claude_hook_mode_noops_for_other_providers(monkeypatch, tmp_path):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    calls = []
    monkeypatch.setattr(main, "run_ensure_ready", lambda s, t: calls.append(True) or 0)
    monkeypatch.setattr("sys.argv", ["freehost", "ensure-ready", "--claude-hook"])
    with pytest.raises(SystemExit) as raised:
        main.run()
    assert raised.value.code == 0
    assert calls == []


def test_configure_opencode_installs_startup_plugin(tmp_path):
    config_dir = tmp_path / "opencode"
    main.configure_opencode(Settings(), config_dir, None, api_key=TEST_KEY, version=1)
    v1 = (config_dir / "plugins" / "freehost.js").read_text()
    assert '"chat.message"' in v1
    assert "providerID" in v1
    assert "ensure-ready" in v1
    assert "wsl.exe" in v1
    assert TEST_KEY not in v1
    main.configure_opencode(Settings(), config_dir, None, api_key=TEST_KEY, version=2)
    v2 = (config_dir / "plugins" / "freehost-v2.js").read_text()
    assert "Plugin.define" in v2
    assert '"context"' in v2
    assert TEST_KEY not in v2
    main.configure_opencode(
        Settings(), config_dir, None, api_key=TEST_KEY, version=1, install_plugin=False
    )
    assert not (config_dir / "plugins" / "freehost.js").exists()
    assert not (config_dir / "plugins" / "freehost-v2.js").exists()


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
    assert oc_data["providers"]["freehost"]["settings"]["apiKey"] == "{file:freehost-api-key}"
    assert key not in (oc_dir / "opencode.jsonc").read_text()
    assert (oc_dir / "freehost-api-key").read_text() == key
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


def test_is_wsl_detects_osrelease_and_env():
    assert main.is_wsl({}, "5.15.90.1-microsoft-standard-WSL2")
    assert main.is_wsl({"WSL_DISTRO_NAME": "Ubuntu"}, "Linux generic")
    assert not main.is_wsl({}, "6.8.0-generic")


def test_normalize_opencode_path_converts_between_windows_and_wsl():
    converted = main.normalize_opencode_path(r"C:\Users\alice\.config\opencode", os_name="posix")
    assert str(converted).replace("\\", "/") == "/mnt/c/Users/alice/.config/opencode"
    converted_back = main.normalize_opencode_path("/mnt/c/Users/alice/.config/opencode", os_name="nt")
    assert str(converted_back) == r"C:\Users\alice\.config\opencode"


def test_resolve_opencode_config_dir_native_uses_xdg_then_home(tmp_path):
    home = tmp_path / "home"
    resolved = main.resolve_opencode_config_dir(
        None, "linux", environ={}, home=home, os_name="posix", osrelease="6.8.0-generic"
    )
    assert resolved == home / ".config" / "opencode"
    resolved = main.resolve_opencode_config_dir(
        None,
        "linux",
        environ={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        home=home,
        os_name="posix",
        osrelease="6.8.0-generic",
    )
    assert resolved == tmp_path / "xdg" / "opencode"


def test_resolve_opencode_config_dir_explicit_wins(tmp_path):
    resolved = main.resolve_opencode_config_dir(
        r"D:\cfg\opencode", "windows", environ={}, home=tmp_path, os_name="posix", osrelease="x"
    )
    assert str(resolved).replace("\\", "/") == "/mnt/d/cfg/opencode"


def make_windows_profile(mnt_root, name, with_config=False):
    profile = mnt_root / "Users" / name
    if with_config:
        (profile / ".config" / "opencode").mkdir(parents=True)
    else:
        profile.mkdir(parents=True)
    return profile


def test_resolve_wsl_windows_desktop_picks_profile_with_existing_config(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "windows_env", lambda name: "")
    make_windows_profile(tmp_path, "alice")
    bob = make_windows_profile(tmp_path, "bob", with_config=True)
    make_windows_profile(tmp_path, "Public")
    resolved = main.resolve_opencode_config_dir(
        None, "auto", environ={}, home=tmp_path, os_name="posix", osrelease="microsoft-standard-WSL2", mnt_root=tmp_path
    )
    assert resolved == bob / ".config" / "opencode"


def test_resolve_wsl_windows_desktop_uses_windows_username_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "windows_env", lambda name: "carol" if name == "USERNAME" else "")
    make_windows_profile(tmp_path, "alice")
    carol = make_windows_profile(tmp_path, "carol")
    resolved = main.resolve_opencode_config_dir(
        None, "windows", environ={}, home=tmp_path, os_name="posix", osrelease="microsoft", mnt_root=tmp_path
    )
    assert resolved == carol / ".config" / "opencode"


def test_resolve_wsl_windows_desktop_uses_windows_xdg(tmp_path, monkeypatch):
    monkeypatch.setattr(
        main, "windows_env", lambda name: r"C:\xdg" if name == "XDG_CONFIG_HOME" else ""
    )
    make_windows_profile(tmp_path, "alice", with_config=True)
    resolved = main.resolve_opencode_config_dir(
        None, "auto", environ={}, home=tmp_path, os_name="posix", osrelease="microsoft", mnt_root=tmp_path
    )
    assert str(resolved).replace("\\", "/") == "/mnt/c/xdg/opencode"


def test_resolve_wsl_windows_desktop_ambiguous_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "windows_env", lambda name: "")
    make_windows_profile(tmp_path, "alice")
    make_windows_profile(tmp_path, "bob")
    with pytest.raises(SystemExit, match="--opencode-config-dir"):
        main.resolve_opencode_config_dir(
            None, "auto", environ={}, home=tmp_path, os_name="posix", osrelease="microsoft", mnt_root=tmp_path
        )


def test_resolve_windows_target_outside_wsl_or_windows_refuses(tmp_path):
    with pytest.raises(SystemExit, match="--opencode-config-dir"):
        main.resolve_opencode_config_dir(
            None, "windows", environ={}, home=tmp_path, os_name="posix", osrelease="6.8.0-generic"
        )


def test_setup_without_model_defaults_to_qwen25_3b(monkeypatch, tmp_path, capsys):
    settings = doctor_settings(monkeypatch, tmp_path)
    assert settings is not None
    monkeypatch.setattr(main, "ColabCLI", FakeColabOk)
    monkeypatch.delenv("FREEHOST_MODEL_ID", raising=False)
    monkeypatch.delenv("FREEHOST_MODEL", raising=False)
    oc_dir = tmp_path / "oc-default"
    cl_dir = tmp_path / "cl-default"
    monkeypatch.setattr(
        "sys.argv",
        [
            "freehost", "setup",
            "--opencode-config-dir", str(oc_dir),
            "--claude-config-dir", str(cl_dir),
        ],
    )
    with pytest.raises(SystemExit) as raised:
        main.run()
    assert raised.value.code == 0
    assert "Selected model: qwen2.5-3b-instruct" in capsys.readouterr().out
    oc_data = json.loads((oc_dir / "opencode.jsonc").read_text())
    assert oc_data["model"] == "freehost/qwen2.5-3b-instruct"
    cl_data = json.loads((cl_dir / "settings.json").read_text())
    assert cl_data["env"]["ANTHROPIC_MODEL"] == "qwen2.5-3b-instruct"
    assert cl_data["env"]["ANTHROPIC_SMALL_FAST_MODEL"] == "qwen2.5-3b-instruct"


def test_configure_commands_default_to_qwen25_3b_and_respect_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.delenv("FREEHOST_API_KEY", raising=False)
    monkeypatch.delenv("FREEHOST_MODEL", raising=False)
    monkeypatch.delenv("FREEHOST_MODEL_ID", raising=False)
    oc_dir = tmp_path / "oc-cfg-default"
    monkeypatch.setattr(
        "sys.argv",
        ["freehost", "configure", "opencode", "--config-dir", str(oc_dir)],
    )
    main.run()
    data = json.loads((oc_dir / "opencode.jsonc").read_text())
    assert data["model"] == "freehost/qwen2.5-3b-instruct"

    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen2.5-1.5b-instruct")
    oc_dir_15 = tmp_path / "oc-cfg-15b"
    monkeypatch.setattr(
        "sys.argv",
        ["freehost", "configure", "opencode", "--config-dir", str(oc_dir_15)],
    )
    main.run()
    data_15 = json.loads((oc_dir_15 / "opencode.jsonc").read_text())
    assert data_15["model"] == "freehost/qwen2.5-1.5b-instruct"

    monkeypatch.delenv("FREEHOST_MODEL_ID", raising=False)
    cl_dir = tmp_path / "cl-cfg-default"
    monkeypatch.setattr(
        "sys.argv",
        ["freehost", "configure", "claude", "--config-dir", str(cl_dir)],
    )
    main.run()
    cl_data = json.loads((cl_dir / "settings.json").read_text())
    assert cl_data["env"]["ANTHROPIC_MODEL"] == "qwen2.5-3b-instruct"
    assert cl_data["env"]["ANTHROPIC_SMALL_FAST_MODEL"] == "qwen2.5-3b-instruct"

    cl_dir_15 = tmp_path / "cl-cfg-15b"
    monkeypatch.setattr(
        "sys.argv",
        [
            "freehost", "configure", "claude",
            "--config-dir", str(cl_dir_15), "--model", "qwen2.5-1.5b-instruct",
        ],
    )
    main.run()
    cl_15 = json.loads((cl_dir_15 / "settings.json").read_text())
    assert cl_15["env"]["ANTHROPIC_MODEL"] == "qwen2.5-1.5b-instruct"


def test_configure_opencode_command_writes_v1_when_requested(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.delenv("FREEHOST_API_KEY", raising=False)
    oc_dir = tmp_path / "oc"
    monkeypatch.setattr(
        "sys.argv",
        [
            "freehost", "configure", "opencode",
            "--config-dir", str(oc_dir), "--version", "1",
            "--model", "qwen2.5-3b-instruct-bnb4",
        ],
    )
    main.run()
    out = capsys.readouterr().out
    key = (tmp_path / "api-key").read_text()
    assert key not in out
    data = json.loads((oc_dir / "opencode.jsonc").read_text())
    assert data["model"] == "freehost/qwen2.5-3b-instruct-bnb4"
    assert data["provider"]["freehost"]["npm"] == "@ai-sdk/openai-compatible"
    assert (oc_dir / "freehost-api-key").read_text() == key


class FakeChild:
    def __init__(self, returncode=None):
        self.returncode = returncode

    def poll(self):
        return self.returncode


def scripted_probe(states):
    remaining = list(states)

    def probe(settings):
        if len(remaining) > 1:
            return remaining.pop(0)
        return remaining[0]

    return probe


def ensure_ready_settings(tmp_path, monkeypatch, **overrides):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("FREEHOST_API_KEY", raising=False)
    return Settings(runtime="colab", **overrides)


def test_ensure_ready_already_ready_does_not_launch(tmp_path, monkeypatch, capsys):
    settings = ensure_ready_settings(tmp_path, monkeypatch)
    launched = []
    probe = scripted_probe([("ready", {"ready": True, "model": settings.model_id})])
    rc = main.run_ensure_ready(settings, 5, probe=probe, launch=lambda s, c: launched.append(True))
    assert rc == 0
    assert launched == []
    assert "FreeHost ready" in capsys.readouterr().out


def test_ensure_ready_absent_launches_once_and_waits(tmp_path, monkeypatch, capsys):
    settings = ensure_ready_settings(tmp_path, monkeypatch)
    states = [
        ("absent", {}),
        ("absent", {}),
        ("starting", {"status": "starting", "ready": False}),
        ("ready", {"ready": True, "model": settings.model_id}),
    ]
    launched = []

    def launch(s, config_dir):
        launched.append(config_dir)
        return FakeChild()

    rc = main.run_ensure_ready(settings, 30, probe=scripted_probe(states), launch=launch)
    assert rc == 0
    assert len(launched) == 1
    assert not (tmp_path / main.STARTUP_LOCK_NAME).exists()


def test_ensure_ready_starting_does_not_launch(tmp_path, monkeypatch):
    settings = ensure_ready_settings(tmp_path, monkeypatch)
    states = [
        ("starting", {"status": "starting", "ready": False}),
        ("ready", {"ready": True, "model": settings.model_id}),
    ]
    launched = []
    rc = main.run_ensure_ready(settings, 30, probe=scripted_probe(states), launch=lambda s, c: launched.append(True))
    assert rc == 0
    assert launched == []


def test_ensure_ready_error_state_is_nonzero_without_launch(tmp_path, monkeypatch, capsys):
    settings = ensure_ready_settings(tmp_path, monkeypatch)
    probe = scripted_probe([("error", {"status": "error", "error": "quota exhausted"})])
    rc = main.run_ensure_ready(settings, 5, probe=probe, launch=lambda s, c: FakeChild())
    assert rc == 1
    assert "quota exhausted" in capsys.readouterr().err


def test_ensure_ready_wrong_service_and_auth_are_nonzero(tmp_path, monkeypatch):
    settings = ensure_ready_settings(tmp_path, monkeypatch)
    for state in ("wrong", "auth"):
        probe = scripted_probe([(state, {})])
        assert main.run_ensure_ready(settings, 5, probe=probe, launch=lambda s, c: FakeChild()) == 1


def test_ensure_ready_timeout_is_nonzero(tmp_path, monkeypatch):
    settings = ensure_ready_settings(tmp_path, monkeypatch)
    probe = scripted_probe([("starting", {"status": "starting", "ready": False})])
    assert main.run_ensure_ready(settings, 0.05, probe=probe, launch=lambda s, c: FakeChild()) == 1


def test_ensure_ready_child_exit_is_nonzero(tmp_path, monkeypatch, capsys):
    settings = ensure_ready_settings(tmp_path, monkeypatch)
    states = [("absent", {}), ("absent", {}), ("starting", {"status": "starting", "ready": False})]
    rc = main.run_ensure_ready(
        settings, 30, probe=scripted_probe(states), launch=lambda s, c: FakeChild(returncode=3)
    )
    assert rc == 1
    assert "exited during startup" in capsys.readouterr().err


def test_startup_lock_breaks_stale_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    lock_dir = tmp_path / main.STARTUP_LOCK_NAME
    lock_dir.mkdir()
    import time as _time

    old = _time.time() - 10000
    os.utime(lock_dir, (old, old))
    lock = main.StartupLock(lock_dir, stale_seconds=60)
    assert lock.acquire(1.0)
    lock.release()
    assert not lock_dir.exists()


def test_probe_freehost_detects_wrong_service(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"hello": "world"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = ensure_ready_settings(tmp_path, monkeypatch, port=server.server_address[1])
        state, _payload = main.probe_freehost(settings)
        assert state == "wrong"
    finally:
        server.shutdown()


def test_ensure_ready_command_launches_real_mock_server(tmp_path, monkeypatch):
    import socket
    import subprocess
    import sys
    import time as _time

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.delenv("FREEHOST_API_KEY", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        ["freehost", "ensure-ready", "--port", str(port), "--timeout", "60"],
    )
    try:
        with pytest.raises(SystemExit) as raised:
            main.run()
        assert raised.value.code == 0
        settings = Settings(runtime="mock", port=port)
        state, payload = main.probe_freehost(settings)
        assert state == "ready"
        assert payload["runtime"] == "mock"
    finally:
        pid_file = tmp_path / main.SERVER_PID_NAME
        if pid_file.exists():
            pid = int(pid_file.read_text().strip())
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, timeout=10)
                else:
                    os.kill(pid, 15)
            except (OSError, subprocess.TimeoutExpired):
                pass
        deadline = _time.time() + 10
        while _time.time() < deadline:
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", port)) != 0:
                    break
            _time.sleep(0.2)


def status_settings(**overrides):
    return Settings(runtime="colab", api_key="supersecretvalue123", **overrides)


def test_status_not_running_without_colab(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    rc = main.run_status(status_settings(), probe=lambda s: ("absent", {}))
    out = capsys.readouterr().out
    assert rc == 1
    assert "not running" in out
    assert "qwen2.5-3b-instruct" in out
    assert "supersecretvalue123" not in out


def test_status_json_ready_redacts_secrets(tmp_path, monkeypatch, capsys):
    import json as _json

    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    payload = {
        "status": "ready",
        "phase": "ready",
        "ready": True,
        "runtime": "colab",
        "model": "qwen2.5-3b-instruct",
        "precision": "fp16",
        "session": "freehost",
        "error": "failed with supersecretvalue123 inside",
        "error_category": "tunnel",
        "recovery_error": None,
        "recovering": False,
        "tunnel_alive": True,
        "hardware": {"gpu": "Tesla T4", "vram_total_mb": 15360, "vram_used_mb": 100, "ram_bytes": 12 * 1024**3, "disk_free_bytes": 50 * 1024**3},
        "remote": {"status": "ready", "phase": "ready", "cache_bytes": 123, "disk_free_bytes": 456},
        "elapsed_seconds": 42.5,
        "phase_elapsed_seconds": 1.5,
    }
    rc = main.run_status(status_settings(), json_output=True, probe=lambda s: ("ready", payload))
    out = capsys.readouterr().out
    data = _json.loads(out)
    assert rc == 0
    assert data["status"] == "ready"
    assert data["phase"] == "ready"
    assert data["local_api"]["reachable"] is True
    assert data["model"]["precision"] == "fp16"
    assert data["hardware"]["gpu"] == "Tesla T4"
    assert data["cache"] == {"cache_bytes": 123, "disk_free_bytes": 456}
    assert "supersecretvalue123" not in out
    assert "<redacted>" in data["error"]


def test_startup_lock_release_does_not_delete_successor_lock(tmp_path):
    lock_dir = tmp_path / main.STARTUP_LOCK_NAME
    lock = main.StartupLock(lock_dir, stale_seconds=60)
    assert lock.acquire(1.0)
    (lock_dir / "owner").write_text("424242\nsuccessor-token\n", encoding="utf-8")
    lock.release()
    assert lock_dir.exists()


@pytest.mark.skipif(os.name == "nt", reason="pid liveness check is POSIX-only")
def test_startup_lock_breaks_dead_owner_lock(tmp_path):
    lock_dir = tmp_path / main.STARTUP_LOCK_NAME
    lock_dir.mkdir()
    (lock_dir / "owner").write_text("999999999\ndead-token\n", encoding="utf-8")
    lock = main.StartupLock(lock_dir, stale_seconds=3600)
    assert lock.acquire(1.0)
    lock.release()
    assert not lock_dir.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_ensure_api_key_tightens_existing_file_permissions(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "api-key"
    path.write_text("existing-key-value-123456", encoding="utf-8")
    os.chmod(path, 0o644)
    assert main.ensure_api_key() == "existing-key-value-123456"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_status_states_starting_recovering_degraded_failed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    settings = status_settings()
    cases = [
        ("starting", {"status": "starting", "phase": "downloading", "ready": False, "runtime": "colab", "model": settings.model_id}, "downloading"),
        ("starting", {"status": "ready", "phase": "ready", "ready": False, "runtime": "colab", "model": settings.model_id, "recovering": True}, "recovering"),
        ("starting", {"status": "degraded", "phase": "degraded", "ready": False, "runtime": "colab", "model": settings.model_id, "recovery_error": "tunnel lost"}, "degraded"),
        ("error", {"status": "error", "phase": "failed", "ready": False, "runtime": "colab", "model": settings.model_id, "error": "quota exhausted"}, "failed"),
    ]
    for state, payload, phase in cases:
        data = main.collect_status(settings, probe=lambda s, p=payload, st=state: (st, p))
        assert data["phase"] == phase
        human = main._status_human(data)
        assert phase in human


def test_status_wrong_service_does_not_echo_foreign_payload(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREEHOST_CONFIG_DIR", str(tmp_path))
    foreign = {"hello": "world", "leak": "supersecretvalue123"}
    rc = main.run_status(status_settings(), probe=lambda s: ("wrong", foreign))
    out = capsys.readouterr().out
    assert rc == 1
    assert "not FreeHost" in out
    assert "world" not in out
    assert "supersecretvalue123" not in out
