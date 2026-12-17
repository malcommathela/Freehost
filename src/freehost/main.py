import argparse
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

import httpx
import uvicorn

from .colab import ColabCLI
from .config import (
    DEFAULT_MODEL_ID,
    MODEL_PROFILES,
    Settings,
    freehost_config_dir,
    human_bytes,
    model_profile,
    requirements_for,
)
from .errors import FreeHostError
from .opencode_plugin import install_opencode_plugin, remove_opencode_plugin

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
CONSUMER_MODELS = (DEFAULT_MODEL_ID, "qwen3-4b-instruct-2507", "qwen2.5-coder-3b-instruct")
OPENCODE_MODELS = tuple(MODEL_PROFILES)
API_KEY_FILE_NAME = "freehost-api-key"
API_KEY_FILE_TEMPLATE = "{file:freehost-api-key}"
OPENCODE_SCHEMA = "https://opencode.ai/config.json"
WINDOWS_SYSTEM_PROFILES = {"public", "default", "default user", "all users"}

def ensure_loopback(host: str) -> None:
    if host not in LOOPBACK_HOSTS:
        raise SystemExit(
            f"FreeHost refuses to bind {host}: the local API must stay on loopback. "
            "Use 127.0.0.1 or put an authenticated proxy in front of it."
        )


def api_key_path() -> Path:
    return freehost_config_dir() / "api-key"


def read_api_key_file() -> str:
    path = api_key_path()
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def ensure_api_key() -> str:
    existing = read_api_key_file()
    if len(existing) >= 16:
        try:
            os.chmod(api_key_path(), 0o600)
        except OSError:
            pass
        return existing
    path = api_key_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_urlsafe(32)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(descriptor, value.encode())
    finally:
        os.close(descriptor)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return value


def load_json_object(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"refusing to modify {path}: it could not be parsed as JSON ({exc}). "
            "Fix or move the file, then re-run; FreeHost will not overwrite it."
        ) from exc
    if not isinstance(data, dict):
        raise SystemExit(f"refusing to modify {path}: top-level JSON value is not an object.")
    return data


def merge_json(path: Path, mutate) -> bool:
    data = load_json_object(path)
    before = json.dumps(data, sort_keys=True)
    mutate(data)
    if json.dumps(data, sort_keys=True) == before:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    created = not path.exists()
    if path.exists():
        backup = path.parent / (path.name + ".freehost.bak")
        backup.write_bytes(path.read_bytes())
    payload = json.dumps(data, indent=2) + "\n"
    if created:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(descriptor, payload.encode("utf-8"))
        finally:
            os.close(descriptor)
    else:
        path.write_text(payload, encoding="utf-8")
    if path.name == "settings.json":
        make_key_file_private(path)
    return True


def is_wsl(environ=None, osrelease: str | None = None) -> bool:
    env = os.environ if environ is None else environ
    if env.get("WSL_DISTRO_NAME") or env.get("WSL_INTEROP"):
        return True
    if osrelease is None:
        try:
            osrelease = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8")
        except OSError:
            osrelease = ""
    lowered = osrelease.lower()
    return "microsoft" in lowered or "wsl" in lowered


def windows_env(name: str) -> str:
    executable = shutil.which("cmd.exe")
    if not executable:
        return ""
    try:
        result = subprocess.run(
            [executable, "/c", f"echo %{name}%"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    value = result.stdout.strip()
    return "" if value.startswith("%") else value


def normalize_opencode_path(raw, *, os_name: str | None = None) -> Path:
    os_name = os.name if os_name is None else os_name
    text = str(raw).strip()
    drive = re.match(r"^([A-Za-z]):(?:[\\/]+(.*))?$", text)
    if drive:
        rest = (drive.group(2) or "").replace("\\", "/")
        if os_name == "nt":
            return Path(drive.group(1).upper() + ":\\" + rest.replace("/", "\\"))
        return Path(f"/mnt/{drive.group(1).lower()}/{rest}") if rest else Path(f"/mnt/{drive.group(1).lower()}")
    mounted = re.match(r"^/mnt/([A-Za-z])(?:/(.*))?$", text)
    if mounted and os_name == "nt":
        rest = (mounted.group(2) or "").replace("/", "\\")
        return Path(mounted.group(1).upper() + ":\\" + rest)
    return Path(text).expanduser()


def native_opencode_config_dir(environ, home: Path) -> Path:
    xdg = environ.get("XDG_CONFIG_HOME", "")
    if xdg:
        return Path(xdg).expanduser() / "opencode"
    return home / ".config" / "opencode"


def windows_user_profiles(mnt_root: Path) -> list[Path]:
    users = mnt_root / "Users"
    if not users.is_dir():
        return []
    return sorted(
        profile
        for profile in users.iterdir()
        if profile.is_dir() and profile.name.lower() not in WINDOWS_SYSTEM_PROFILES
    )


def resolve_windows_desktop_config_dir(mnt_root: Path, os_name: str | None = None) -> Path:
    xdg = windows_env("XDG_CONFIG_HOME")
    if xdg:
        return normalize_opencode_path(xdg, os_name=os_name) / "opencode"
    profiles = windows_user_profiles(mnt_root)
    existing = [p for p in profiles if (p / ".config" / "opencode").is_dir()]
    pool = existing or profiles
    username = windows_env("USERNAME")
    if username:
        named = [p for p in pool if p.name.lower() == username.lower()]
        if len(named) == 1:
            return named[0] / ".config" / "opencode"
    if len(pool) == 1:
        return pool[0] / ".config" / "opencode"
    candidates = ", ".join(str(p) for p in pool) or f"no user profiles under {mnt_root / 'Users'}"
    raise SystemExit(
        "could not determine the Windows OpenCode Desktop config directory "
        f"(candidates: {candidates}); re-run with --opencode-config-dir "
        "/mnt/c/Users/<you>/.config/opencode"
    )


def resolve_opencode_config_dir(
    explicit=None,
    target: str = "auto",
    *,
    environ=None,
    home: Path | None = None,
    os_name: str | None = None,
    osrelease: str | None = None,
    mnt_root: Path | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    os_name = os.name if os_name is None else os_name
    home = Path.home() if home is None else home
    if explicit:
        return normalize_opencode_path(explicit, os_name=os_name)
    if target not in {"auto", "linux", "windows"}:
        raise SystemExit(f"unknown OpenCode target '{target}'; use auto, linux, or windows")
    wsl = os_name == "posix" and is_wsl(env, osrelease)
    want_windows = target == "windows" or (target == "auto" and (os_name == "nt" or wsl))
    if not want_windows:
        return native_opencode_config_dir(env, home)
    if os_name == "nt":
        return native_opencode_config_dir(env, home)
    if wsl:
        return resolve_windows_desktop_config_dir(mnt_root or Path("/mnt/c"), os_name=os_name)
    raise SystemExit(
        "OpenCode Desktop runs on Windows, but this environment is neither Windows nor WSL; "
        "pass --opencode-config-dir explicitly"
    )


def opencode_model_entries(version: int) -> dict:
    entries = {}
    for model_id in OPENCODE_MODELS:
        profile = model_profile(model_id)
        assert profile is not None
        limits = {"context": profile.context_tokens, "output": profile.output_tokens}
        if version == 2:
            entries[model_id] = {
                "name": profile.hf_id,
                "limit": limits,
                "capabilities": {
                    "tools": True,
                    "input": ["text"],
                    "output": ["text"],
                    "temperature": True,
                },
            }
        else:
            entries[model_id] = {
                "name": profile.hf_id,
                "limit": limits,
                "tool_call": True,
                "attachment": False,
                "modalities": {"input": ["text"], "output": ["text"]},
            }
    return entries


def detect_opencode_version(data: dict, version: int | None = None) -> int:
    if version is not None:
        if version not in (1, 2):
            raise SystemExit(f"unsupported OpenCode config version {version}; use 1 or 2")
        return version
    if "providers" in data:
        return 2
    if "provider" in data:
        return 1
    return 2


def resolve_opencode_api_key(settings: Settings, api_key: str | None) -> str:
    if settings.api_key.strip():
        return settings.api_key.strip()
    for candidate in (api_key or "", read_api_key_file()):
        if len(candidate.strip()) >= 16:
            return candidate.strip()
    raise SystemExit(
        "refusing to configure OpenCode without a FreeHost API key; "
        "run `freehost setup` or `freehost configure opencode` so a key is generated first"
    )


def make_key_file_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def write_opencode_api_key(config_dir: Path, api_key: str) -> Path:
    path = config_dir / API_KEY_FILE_NAME
    config_dir.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            if path.read_text(encoding="utf-8").strip() == api_key:
                make_key_file_private(path)
                return path
        except OSError:
            pass
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(descriptor, api_key.encode())
    finally:
        os.close(descriptor)
    make_key_file_private(path)
    return path


def configure_opencode(
    settings: Settings,
    config_dir: Path,
    model_id: str | None,
    api_key: str | None = None,
    version: int | None = None,
    install_plugin: bool = True,
) -> Path:
    path = config_dir / "opencode.jsonc"
    data = load_json_object(path)
    resolved_key = resolve_opencode_api_key(settings, api_key)
    detected = detect_opencode_version(data, version)
    host = "127.0.0.1" if settings.host == "localhost" else settings.host
    base_url = f"http://{host}:{settings.port}/v1"
    write_opencode_api_key(config_dir, resolved_key)

    def mutate(current: dict) -> None:
        current.setdefault("$schema", OPENCODE_SCHEMA)
        if detected == 2:
            provider = {
                "name": "FreeHost",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": base_url, "apiKey": API_KEY_FILE_TEMPLATE},
                "compatibility": {"maxTokensField": "max_tokens"},
                "models": opencode_model_entries(2),
            }
            current.setdefault("providers", {})["freehost"] = provider
        else:
            provider = {
                "npm": "@ai-sdk/openai-compatible",
                "name": "FreeHost",
                "options": {"baseURL": base_url, "apiKey": API_KEY_FILE_TEMPLATE},
                "models": opencode_model_entries(1),
            }
            current.setdefault("provider", {})["freehost"] = provider
        if model_id:
            current["model"] = f"freehost/{model_id}"

    merge_json(path, mutate)
    if install_plugin:
        install_opencode_plugin(config_dir, detected)
    else:
        remove_opencode_plugin(config_dir)
    return path


CLAUDE_HOOK_COMMAND = "freehost ensure-ready --claude-hook"
CLAUDE_HOOK_TIMEOUT = 960


def configure_claude(
    settings: Settings,
    config_dir: Path,
    model_id: str,
    api_key: str,
    install_startup_hook: bool = True,
) -> Path:
    path = config_dir / "settings.json"

    def mutate(current: dict) -> None:
        env = current.setdefault("env", {})
        env["ANTHROPIC_BASE_URL"] = f"http://{settings.host}:{settings.port}"
        env["ANTHROPIC_AUTH_TOKEN"] = api_key
        env["ANTHROPIC_MODEL"] = model_id
        env["ANTHROPIC_SMALL_FAST_MODEL"] = model_id
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        groups = current.setdefault("hooks", {}).setdefault("UserPromptSubmit", [])
        if install_startup_hook:
            ours = {
                "hooks": [
                    {
                        "type": "command",
                        "command": CLAUDE_HOOK_COMMAND,
                        "timeout": CLAUDE_HOOK_TIMEOUT,
                    }
                ]
            }
            kept = [
                group
                for group in groups
                if not any(
                    str(handler.get("command", "")).startswith("freehost ensure-ready")
                    for handler in group.get("hooks", [])
                    if isinstance(handler, dict)
                )
            ]
            groups[:] = [*kept, ours]
        else:
            groups[:] = [
                group
                for group in groups
                if not any(
                    str(handler.get("command", "")).startswith("freehost ensure-ready")
                    for handler in group.get("hooks", [])
                    if isinstance(handler, dict)
                )
            ]

    merge_json(path, mutate)
    return path


def collect_checks(settings: Settings) -> list[tuple[str, str]]:
    checks: list[tuple[str, str]] = []
    if sys.version_info >= (3, 10):
        checks.append(("OK", f"Python {sys.version_info.major}.{sys.version_info.minor}"))
    else:
        checks.append(("FAIL", f"Python {sys.version_info.major}.{sys.version_info.minor} is too old; need 3.10+"))
    cli = ColabCLI(settings.colab_bin)
    try:
        version = cli.require_installed()
        checks.append(("OK", f"Colab CLI {version}"))
    except FreeHostError as exc:
        checks.append(("FAIL", f"Colab CLI not available: {exc}; install with `uv tool install google-colab-cli`"))
        return checks
    try:
        cli.auth_state()
        checks.append(("OK", "Colab authentication present"))
    except FreeHostError as exc:
        checks.append(("FAIL", f"Colab authentication needed: {exc}; run `colab sessions` and approve in a browser"))
    if shutil.which("ssh"):
        checks.append(("OK", "ssh client found"))
    else:
        checks.append(("FAIL", "ssh client not found on PATH; install OpenSSH client"))
    key = settings.resolved_ssh_key()
    if key.exists():
        checks.append(("OK", f"SSH key found at {key}"))
    else:
        checks.append(("FAIL", f"SSH key missing at {key}; generate one with `ssh-keygen -t ed25519`"))
    try:
        freehost_config_dir().mkdir(parents=True, exist_ok=True)
        checks.append(("OK", f"FreeHost config dir {freehost_config_dir()}"))
    except OSError as exc:
        checks.append(("FAIL", f"FreeHost config dir not writable: {exc}"))
    if settings.host in LOOPBACK_HOSTS:
        checks.append(("OK", f"local API bind {settings.host} is loopback"))
    else:
        checks.append(("FAIL", f"local API bind {settings.host} is not loopback; FreeHost refuses non-loopback binds"))
    checks.extend(model_requirement_checks(settings))
    try:
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            response = client.get(f"http://{settings.host}:{settings.port}/health")
        state = response.json().get("status", "?")
        checks.append(("OK", f"local API responding at {settings.host}:{settings.port} (status={state})"))
    except Exception:
        checks.append(("WARN", f"local API not responding at {settings.host}:{settings.port}; start it with `freehost start`"))
    return checks


def print_checks(checks: list[tuple[str, str]]) -> None:
    for level, message in checks:
        print(f"[{level}] {message}")


def run_doctor(settings: Settings) -> int:
    checks = collect_checks(settings)
    print_checks(checks)
    return 1 if any(level == "FAIL" for level, _ in checks) else 0


def choose_model(requested: str | None) -> str:
    if requested:
        return requested
    if sys.stdin.isatty():
        print("Verified models:")
        for index, model_id in enumerate(CONSUMER_MODELS, start=1):
            profile = model_profile(model_id)
            print(f"  {index}. {model_id} ({profile.hf_id})")
        for _ in range(3):
            answer = input(f"Choose a model [1-{len(CONSUMER_MODELS)}] (default 1): ").strip()
            if not answer:
                return CONSUMER_MODELS[0]
            if answer.isdigit() and 1 <= int(answer) <= len(CONSUMER_MODELS):
                return CONSUMER_MODELS[int(answer) - 1]
            if answer in CONSUMER_MODELS:
                return answer
            print("Please enter a number from the list.")
    return CONSUMER_MODELS[0]


def run_setup(args, settings: Settings) -> int:
    print("FreeHost setup")
    model_id = choose_model(args.model)
    profile = model_profile(model_id)
    assert profile is not None
    chosen = replace(
        settings,
        model_id=model_id,
        model=profile.hf_id,
        context_tokens=profile.context_tokens,
        output_tokens=profile.output_tokens,
    )
    checks = collect_checks(chosen)
    print_checks(checks)
    if any(level == "FAIL" for level, _ in checks):
        print("Fix the FAIL items above, then re-run `freehost setup`. Nothing was changed.")
        return 1
    api_key = ensure_api_key()
    print(f"Selected model: {model_id} ({profile.hf_id})")
    print(f"Local API key ready at {api_key_path()} (value not shown)")
    if not args.no_opencode:
        config_dir = resolve_opencode_config_dir(args.opencode_config_dir, args.opencode_target)
        path = configure_opencode(
            chosen,
            config_dir,
            model_id,
            api_key=api_key,
            version=args.opencode_version,
            install_plugin=not args.no_opencode_startup_plugin,
        )
        print(f"OpenCode: configured {path}")
        print(f"OpenCode API key file: {config_dir / API_KEY_FILE_NAME} (value not shown)")
    if not args.no_claude:
        config_dir = Path(args.claude_config_dir).expanduser() if args.claude_config_dir else Path.home() / ".claude"
        path = configure_claude(
            chosen, config_dir, model_id, api_key,
            install_startup_hook=not args.no_claude_startup_hook,
        )
        print(f"Claude Code: configured {path}")
    print("Next steps:")
    print(f"  export FREEHOST_MODEL_ID={model_id}")
    print("  freehost start")
    host = "127.0.0.1" if chosen.host == "localhost" else chosen.host
    print(f"  verify the API from the machine running your harness: curl http://{host}:{chosen.port}/health")
    print("  then launch your harness and select the FreeHost model")
    return 0


def print_models() -> None:
    print(
        f"{'MODEL ID':<34} {'HUGGING FACE':<42} {'PRECISION':<10} {'ARTIFACT':<12} "
        f"{'MIN VRAM':<12} CONTEXT  OUTPUT  CONSUMER  SOURCE"
    )
    for model_id, profile in MODEL_PROFILES.items():
        consumer = "yes" if model_id in CONSUMER_MODELS else "no"
        print(
            f"{model_id:<34} {profile.hf_id:<42} {profile.precision:<10} "
            f"{human_bytes(profile.artifact_bytes):<12} {human_bytes(profile.min_vram_bytes):<12} "
            f"{profile.context_tokens:<9}{profile.output_tokens:<8}{consumer:<10} {profile.resources_source}"
        )


def model_requirement_checks(settings: Settings) -> list[tuple[str, str]]:
    requirements = requirements_for(settings)
    profile = requirements.profile
    if not requirements.known:
        level = "OK" if settings.allow_resource_override else "WARN"
        detail = (
            "custom model requirements are unknown; FREEHOST_ALLOW_RESOURCE_OVERRIDE=1 is set, "
            "so startup proceeds and remote metadata preflight runs before download"
            if settings.allow_resource_override
            else "custom model requirements are unknown; startup requires "
            "FREEHOST_ALLOW_RESOURCE_OVERRIDE=1 (remote metadata preflight then runs before download)"
        )
        return [(level, detail)]
    checks: list[tuple[str, str]] = [
        (
            "OK",
            f"model {profile.model_id} ({requirements.precision}) requires "
            f"artifact {human_bytes(requirements.artifact_bytes)}, "
            f"RAM {human_bytes(requirements.min_ram_bytes)}, "
            f"VRAM {human_bytes(requirements.min_vram_bytes)} [{profile.resources_source}]",
        )
    ]
    if (
        requirements.artifact_bytes is not None
        and requirements.artifact_bytes > settings.cache_max_bytes
    ):
        checks.append(
            (
                "FAIL",
                f"cache budget {human_bytes(settings.cache_max_bytes)} is smaller than the "
                f"{human_bytes(requirements.artifact_bytes)} model artifact; raise FREEHOST_CACHE_MAX_BYTES",
            )
        )
    else:
        checks.append(
            (
                "OK",
                f"cache budget {human_bytes(settings.cache_max_bytes)} with "
                f"{human_bytes(settings.disk_reserve_bytes)} disk reserve",
            )
        )
    return checks


_CACHE_SCRIPT = """
import json
import sys
sys.path.insert(0, "/content/freehost")
import remote_agent
{action}
print("FREEHOST_CACHE_JSON=" + json.dumps(result))
"""


DEFAULT_ENSURE_READY_TIMEOUT = 900.0
STARTUP_LOCK_STALE_SECONDS = 120.0
SERVER_LOG_NAME = "server.log"
SERVER_PID_NAME = "server.pid"
STARTUP_LOCK_NAME = "startup.lock"


def resolved_api_key(settings: Settings) -> str:
    return settings.api_key.strip() or read_api_key_file()


def _probe_http(settings: Settings, path: str, *, headers: dict | None = None):
    host = "127.0.0.1" if settings.host == "localhost" else settings.host
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        return client.get(f"http://{host}:{settings.port}{path}", headers=headers or {})


def _is_freehost_health(settings: Settings, payload) -> bool:
    if not isinstance(payload, dict):
        return False
    runtime = payload.get("runtime")
    if runtime not in {"colab", "mock"}:
        return False
    if runtime == "mock":
        return True
    return payload.get("model") in {settings.model_id, settings.model} or not payload.get("model")


def probe_freehost(settings: Settings) -> tuple[str, dict]:
    try:
        response = _probe_http(settings, "/health")
    except (httpx.HTTPError, OSError):
        return "absent", {}
    try:
        payload = response.json()
    except ValueError:
        return "wrong", {}
    if response.status_code != 200 or not _is_freehost_health(settings, payload):
        return "wrong", payload if isinstance(payload, dict) else {}
    key = resolved_api_key(settings)
    if key:
        try:
            models = _probe_http(settings, "/v1/models", headers={"Authorization": f"Bearer {key}"})
        except (httpx.HTTPError, OSError):
            return "auth", payload
        if models.status_code == 401:
            return "auth", payload
    if payload.get("ready") is True:
        return "ready", payload
    if payload.get("status") == "error":
        return "error", payload
    return "starting", payload


def _pid_alive(pid: int) -> bool:
    if pid <= 0 or os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class StartupLock:
    def __init__(self, path: Path, *, stale_seconds: float = STARTUP_LOCK_STALE_SECONDS):
        self.path = path
        self.stale_seconds = stale_seconds
        self.acquired = False
        self._token = secrets.token_hex(16)

    def _owner_pid(self) -> int | None:
        try:
            first = (self.path / "owner").read_text(encoding="utf-8").splitlines()[0]
            return int(first.strip())
        except (OSError, ValueError, IndexError):
            return None

    def acquire(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(timeout, 0.0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                self.path.mkdir()
                (self.path / "owner").write_text(
                    f"{os.getpid()}\n{self._token}\n", encoding="utf-8"
                )
                self.acquired = True
                return True
            except FileExistsError:
                owner_pid = self._owner_pid()
                owner_dead = owner_pid is not None and not _pid_alive(owner_pid)
                try:
                    age = time.time() - self.path.stat().st_mtime
                except OSError:
                    age = 0.0
                if owner_dead or age > self.stale_seconds:
                    shutil.rmtree(self.path, ignore_errors=True)
                    continue
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.2)
            except OSError:
                return False

    def release(self) -> None:
        if not self.acquired:
            return
        self.acquired = False
        try:
            lines = (self.path / "owner").read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        if len(lines) >= 2 and lines[1].strip() != self._token:
            return
        shutil.rmtree(self.path, ignore_errors=True)


def launch_freehost(settings: Settings, config_dir: Path):
    config_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if "FREEHOST_RUNTIME" not in env:
        env["FREEHOST_RUNTIME"] = "colab"
    env["FREEHOST_HOST"] = settings.host
    env["FREEHOST_PORT"] = str(settings.port)
    env["FREEHOST_MODEL_ID"] = settings.model_id
    env["FREEHOST_MODEL"] = settings.model
    key = resolved_api_key(settings)
    if key:
        env["FREEHOST_API_KEY"] = key
    log_path = config_dir / SERVER_LOG_NAME
    log_handle = open(log_path, "ab")
    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_handle,
        "stderr": subprocess.STDOUT,
        "env": env,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        child = subprocess.Popen(
            [sys.executable, "-m", "freehost.main", "serve",
             "--host", settings.host, "--port", str(settings.port)],
            **kwargs,
        )
    finally:
        log_handle.close()
    (config_dir / SERVER_PID_NAME).write_text(str(child.pid), encoding="utf-8")
    return child


def _stage_message(state: str, payload: dict) -> str:
    status = payload.get("status") or state
    if status == "starting":
        return "FreeHost is starting: connecting to Colab and provisioning the remote runtime..."
    if status == "degraded":
        detail = payload.get("recovery_error") or "remote runtime is recovering"
        return f"FreeHost is waiting for the remote runtime ({detail})..."
    return f"FreeHost is starting (status: {status})..."


def claude_hook_applies(settings: Settings) -> bool:
    parsed = urlparse(os.getenv("ANTHROPIC_BASE_URL", ""))
    if not parsed.hostname:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
    configured = "127.0.0.1" if settings.host == "localhost" else settings.host
    return host == configured and port == settings.port


def run_ensure_ready(settings: Settings, timeout: float, *, probe=None, launch=None) -> int:
    probe = probe or probe_freehost
    launch = launch or launch_freehost
    config_dir = freehost_config_dir()
    deadline = time.monotonic() + max(timeout, 0.0)
    state, payload = probe(settings)
    if state == "auth":
        print(
            "FreeHost is reachable but rejects the configured API key. "
            "Re-run `freehost setup` so the harness key and the server key match.",
            file=sys.stderr,
        )
        return 1
    if state == "wrong":
        print(
            f"Something that is not FreeHost is responding at {settings.host}:{settings.port}; "
            "refusing to start another FreeHost process on top of it.",
            file=sys.stderr,
        )
        return 1
    if state == "error":
        print(
            f"FreeHost startup failed: {payload.get('error') or 'unknown error'}. "
            f"See {config_dir / SERVER_LOG_NAME} or run `freehost doctor`.",
            file=sys.stderr,
        )
        return 1
    if state == "ready":
        print(f"FreeHost ready at http://{settings.host}:{settings.port} (model {payload.get('model') or settings.model_id})")
        return 0

    child = None
    if state == "absent":
        remaining = max(deadline - time.monotonic(), 0.0)
        lock = StartupLock(config_dir / STARTUP_LOCK_NAME)
        if lock.acquire(min(STARTUP_LOCK_STALE_SECONDS, remaining)):
            try:
                state, payload = probe(settings)
                if state == "absent":
                    print("FreeHost is not running; starting it now (first start can take several minutes)...", file=sys.stderr)
                    try:
                        child = launch(settings, config_dir)
                    except OSError as exc:
                        print(f"Failed to launch FreeHost: {exc}", file=sys.stderr)
                        return 1
                elif state == "ready":
                    print(f"FreeHost ready at http://{settings.host}:{settings.port} (model {payload.get('model') or settings.model_id})")
                    return 0
                elif state == "auth":
                    print("FreeHost is reachable but rejects the configured API key.", file=sys.stderr)
                    return 1
                elif state == "wrong":
                    print(f"Something that is not FreeHost is responding at {settings.host}:{settings.port}.", file=sys.stderr)
                    return 1
                elif state == "error":
                    print(f"FreeHost startup failed: {payload.get('error') or 'unknown error'}.", file=sys.stderr)
                    return 1
            finally:
                lock.release()
        else:
            print("Another FreeHost startup is already in progress; waiting for it...", file=sys.stderr)

    last_stage = ""
    while time.monotonic() < deadline:
        if child is not None and child.poll() is not None:
            state, payload = probe(settings)
            if state != "ready":
                print(
                    f"FreeHost process exited during startup (code {child.returncode}). "
                    f"See {config_dir / SERVER_LOG_NAME} or run `freehost doctor`.",
                    file=sys.stderr,
                )
                return 1
        state, payload = probe(settings)
        if state == "ready":
            print(f"FreeHost ready at http://{settings.host}:{settings.port} (model {payload.get('model') or settings.model_id})")
            return 0
        if state == "auth":
            print("FreeHost is reachable but rejects the configured API key.", file=sys.stderr)
            return 1
        if state == "wrong":
            print(f"Something that is not FreeHost is responding at {settings.host}:{settings.port}.", file=sys.stderr)
            return 1
        if state == "error":
            print(
                f"FreeHost startup failed: {payload.get('error') or 'unknown error'}. "
                f"See {config_dir / SERVER_LOG_NAME} or run `freehost doctor`.",
                file=sys.stderr,
            )
            return 1
        stage = _stage_message(state, payload)
        if stage != last_stage:
            print(stage, file=sys.stderr)
            last_stage = stage
        time.sleep(min(2.0, max(deadline - time.monotonic(), 0.01)))
    print(
        f"FreeHost did not become ready within {timeout:.0f}s. "
        f"Check {config_dir / SERVER_LOG_NAME}, run `freehost doctor`, and check Colab quota/authentication.",
        file=sys.stderr,
    )
    return 1


def _redact_value(value, secrets):
    from .errors import redact_secret

    if isinstance(value, str):
        return redact_secret(value, secrets)
    if isinstance(value, dict):
        return {key: _redact_value(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_value(item, secrets) for item in value]
    return value


def collect_status(settings: Settings, *, probe=None) -> dict:
    from .errors import classify_error, redact_secret

    probe = probe or probe_freehost
    state, payload = probe(settings)
    if not isinstance(payload, dict):
        payload = {}
    reachable = state != "absent"
    is_freehost = reachable and _is_freehost_health(settings, payload) if reachable else False
    health = payload if is_freehost else {}
    remote = health.get("remote") if isinstance(health.get("remote"), dict) else None
    hardware = health.get("hardware") if isinstance(health.get("hardware"), dict) else None
    if hardware is None and remote is not None:
        hardware = {
            key: remote[key]
            for key in ("gpu", "vram_total_mb", "vram_used_mb")
            if key in remote
        } or None
    precision = health.get("precision") or requirements_for(settings).precision
    status = health.get("status") or ("not_running" if state == "absent" else state)
    phase = health.get("phase")
    if not phase:
        phase = {
            "ready": "ready",
            "starting": "starting",
            "error": "failed",
            "degraded": "degraded",
            "absent": "not_running",
            "wrong": "unknown",
            "auth": "unknown",
        }.get(str(status), str(status))
    if health.get("recovering"):
        phase = "recovering"
    cache = None
    if remote is not None and ("cache_bytes" in remote or "disk_free_bytes" in remote):
        cache = {
            "cache_bytes": remote.get("cache_bytes"),
            "disk_free_bytes": remote.get("disk_free_bytes"),
        }
    error = health.get("error")
    recovery_error = health.get("recovery_error")
    category = health.get("error_category")
    if not category and (error or recovery_error):
        category = classify_error(error or recovery_error).value
    result = {
        "status": status,
        "phase": phase,
        "local_api": {
            "reachable": bool(is_freehost),
            "responding": bool(reachable),
            "state": state,
            "url": f"http://{'127.0.0.1' if settings.host == 'localhost' else settings.host}:{settings.port}",
            "ready": health.get("ready") is True,
        },
        "runtime": health.get("runtime") or settings.runtime,
        "session": health.get("session") or settings.colab_session,
        "model": {
            "model_id": settings.model_id,
            "hf_model": settings.model,
            "precision": precision,
        },
        "hardware": hardware,
        "remote": remote,
        "tunnel_alive": health.get("tunnel_alive"),
        "cache": cache,
        "recovery": {
            "recovering": bool(health.get("recovering")),
            "error": redact_secret(str(recovery_error)) if recovery_error else None,
            "error_category": category,
            "attempts_used": health.get("recovery_attempts_used"),
            "startup_attempts": health.get("startup_attempts"),
        },
        "error": redact_secret(str(error)) if error else None,
        "started_at": health.get("started_at"),
        "updated_at": health.get("updated_at"),
        "elapsed_seconds": health.get("elapsed_seconds"),
        "phase_elapsed_seconds": health.get("phase_elapsed_seconds"),
    }
    return _redact_value(result, [resolved_api_key(settings)])


def _status_human(data: dict) -> str:
    lines = [f"FreeHost status: {data['status']} (phase: {data['phase']})"]
    local = data["local_api"]
    if local["responding"] and local["reachable"]:
        lines.append(f"Local API: reachable at {local['url']} (state: {local['state']})")
    elif local["responding"]:
        lines.append(f"Local API: something that is not FreeHost is responding at {local['url']}")
    else:
        lines.append(f"Local API: not running at {local['url']}")
    model = data["model"]
    lines.append(f"Model: {model['model_id']} ({model['hf_model']}, precision {model['precision']})")
    lines.append(f"Runtime: {data['runtime']} (session: {data['session']})")
    hardware = data.get("hardware") or {}
    if hardware:
        parts = []
        if hardware.get("gpu"):
            parts.append(f"GPU {hardware['gpu']}")
        if hardware.get("vram_total_mb") is not None:
            parts.append(f"VRAM {hardware.get('vram_used_mb')} of {hardware.get('vram_total_mb')} MiB used")
        if hardware.get("ram_bytes") is not None:
            parts.append(f"RAM {human_bytes(hardware['ram_bytes'])}")
        if hardware.get("disk_free_bytes") is not None:
            parts.append(f"disk free {human_bytes(hardware['disk_free_bytes'])}")
        if parts:
            lines.append("Hardware: " + ", ".join(parts))
    tunnel = data.get("tunnel_alive")
    lines.append(f"Tunnel: {'alive' if tunnel else 'not alive' if tunnel is False else 'unknown'}")
    remote = data.get("remote") or {}
    agent = remote.get("status") if isinstance(remote, dict) else None
    lines.append(f"Remote agent: {agent or 'unknown'}")
    cache = data.get("cache") or {}
    if cache:
        lines.append(
            f"Cache: {human_bytes(cache.get('cache_bytes'))} used, "
            f"{human_bytes(cache.get('disk_free_bytes'))} disk free"
        )
    recovery = data["recovery"]
    if recovery.get("recovering"):
        lines.append("Recovery: in progress")
    elif recovery.get("error"):
        lines.append(f"Recovery: {recovery['error']}")
    if data.get("error"):
        lines.append(f"Error: {data['error']}")
    if recovery.get("error_category"):
        lines.append(f"Error category: {recovery['error_category']}")
    if data.get("elapsed_seconds") is not None:
        lines.append(f"Elapsed: {data['elapsed_seconds']}s (phase {data.get('phase_elapsed_seconds')}s)")
    return "\n".join(lines)


def run_status(settings: Settings, *, json_output: bool = False, probe=None) -> int:
    data = collect_status(settings, probe=probe)
    if json_output:
        print(json.dumps(data, indent=2))
    else:
        print(_status_human(data))
    return 0 if data["local_api"]["reachable"] else 1


def run_cache(settings: Settings, action: str) -> int:
    if action == "prune":
        body = (
            "result = remote_agent.prune_cache(active_repo=remote_agent.MODEL, "
            f"max_bytes={settings.cache_max_bytes!r})"
        )
    else:
        body = (
            "result = remote_agent.cache_usage()\n"
            f"result['cache_max_bytes'] = {settings.cache_max_bytes!r}\n"
            "result['active_repo'] = remote_agent.MODEL"
        )
    code = _CACHE_SCRIPT.format(action=body)
    try:
        result = ColabCLI(settings.colab_bin).exec_python(
            settings.colab_session, code, timeout=180.0
        )
    except FreeHostError as exc:
        raise SystemExit(
            f"remote cache {action} failed: {exc}. Is the Colab session running? "
            "Start FreeHost (freehost start) or check `freehost status`."
        ) from exc
    marker = "FREEHOST_CACHE_JSON="
    payload = None
    for line in (result.stdout or "").splitlines():
        if line.strip().startswith(marker):
            payload = json.loads(line.strip()[len(marker) :])
    if payload is None:
        raise SystemExit("remote cache command returned no result; check the Colab session")
    if action == "prune":
        if payload.get("error"):
            print(f"Prune refused: {payload['error']}")
            return 1
        deleted = ", ".join(payload.get("deleted") or []) or "none"
        print(
            f"Pruned inactive models: {deleted}; freed {human_bytes(payload.get('freed_bytes'))}; "
            f"cache now {human_bytes(payload.get('cache_bytes'))} "
            f"(protected active model {payload.get('protected_repo')})"
        )
    else:
        print(
            f"Remote cache: {human_bytes(payload.get('cache_bytes'))} of "
            f"{human_bytes(payload.get('cache_max_bytes'))}; "
            f"disk free {human_bytes(payload.get('disk_free_bytes'))}; "
            f"active {payload.get('active_repo')}"
        )
        for model in payload.get("models") or []:
            print(f"  {model.get('repo')}: {human_bytes(model.get('bytes'))}")
    return 0


def run() -> None:
    parser = argparse.ArgumentParser(prog="freehost", description="Local-first remote GPU backend")
    parser.set_defaults(host=None, port=None)
    subcommands = parser.add_subparsers(dest="command")
    serve = subcommands.add_parser("serve", aliases=["start"], help="start the local OpenAI-compatible API")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    subcommands.add_parser("down", aliases=["stop"], help="stop the managed Colab session")
    status_parser = subcommands.add_parser(
        "status", help="show local API and remote runtime status"
    )
    status_parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    status_parser.add_argument("--host", default=None)
    status_parser.add_argument("--port", type=int, default=None)
    subcommands.add_parser("models", help="list supported models")
    cache_parser = subcommands.add_parser("cache", help="inspect or prune the remote model cache")
    cache_sub = cache_parser.add_subparsers(dest="cache_action", required=True)
    cache_sub.add_parser("status", help="show remote cache usage")
    cache_sub.add_parser("prune", help="delete inactive cached models down to the cache budget")
    subcommands.add_parser("doctor", help="check prerequisites and runtime reachability")
    ensure_ready = subcommands.add_parser(
        "ensure-ready",
        help="start FreeHost if needed and wait until the configured model is ready",
    )
    ensure_ready.add_argument("--timeout", type=float, default=None, help="cold-start timeout in seconds")
    ensure_ready.add_argument("--host", default=None)
    ensure_ready.add_argument("--port", type=int, default=None)
    ensure_ready.add_argument("--model-id", default=None)
    ensure_ready.add_argument(
        "--claude-hook",
        action="store_true",
        help="Claude Code UserPromptSubmit mode: no-op unless ANTHROPIC_BASE_URL points at FreeHost",
    )
    setup_parser = subcommands.add_parser("setup", help="check prerequisites, choose a model, and configure harnesses")
    setup_parser.add_argument("--model", choices=list(CONSUMER_MODELS), default=None)
    setup_parser.add_argument("--no-opencode", action="store_true")
    setup_parser.add_argument("--no-claude", action="store_true")
    setup_parser.add_argument("--opencode-config-dir", default=None)
    setup_parser.add_argument("--opencode-target", choices=["auto", "linux", "windows"], default="auto")
    setup_parser.add_argument("--opencode-version", type=int, choices=[1, 2], default=None)
    setup_parser.add_argument("--claude-config-dir", default=None)
    setup_parser.add_argument("--no-opencode-startup-plugin", action="store_true")
    setup_parser.add_argument("--no-claude-startup-hook", action="store_true")
    configure_parser = subcommands.add_parser("configure", help="write harness configuration")
    configure_sub = configure_parser.add_subparsers(dest="configure_target", required=True)
    oc = configure_sub.add_parser("opencode", help="configure OpenCode")
    oc.add_argument("--model", choices=list(OPENCODE_MODELS), default=None)
    oc.add_argument("--config-dir", "--opencode-config-dir", dest="config_dir", default=None)
    oc.add_argument("--target", choices=["auto", "linux", "windows"], default="auto")
    oc.add_argument("--version", type=int, choices=[1, 2], default=None, dest="opencode_version")
    oc.add_argument("--no-startup-plugin", action="store_true")
    cl = configure_sub.add_parser("claude", help="configure Claude Code")
    cl.add_argument("--model", choices=list(OPENCODE_MODELS), default=None)
    cl.add_argument("--config-dir", default=None)
    cl.add_argument("--no-startup-hook", action="store_true")
    args = parser.parse_args()
    args.command = {"start": "serve", "stop": "down"}.get(args.command, args.command)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "models":
        print_models()
        return

    try:
        settings = Settings.from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.command == "cache":
        raise SystemExit(run_cache(settings, args.cache_action))

    if args.command == "doctor":
        raise SystemExit(run_doctor(settings))

    if args.command == "setup":
        raise SystemExit(run_setup(args, settings))

    if args.command == "configure":
        api_key = ensure_api_key()
        if args.configure_target == "opencode":
            config_dir = resolve_opencode_config_dir(args.config_dir, args.target)
            path = configure_opencode(
                settings,
                config_dir,
                args.model or settings.model_id,
                api_key=api_key,
                version=args.opencode_version,
                install_plugin=not args.no_startup_plugin,
            )
        else:
            config_dir = Path(args.config_dir).expanduser() if args.config_dir else Path.home() / ".claude"
            path = configure_claude(
                settings, config_dir, args.model or settings.model_id, api_key,
                install_startup_hook=not args.no_startup_hook,
            )
        print(f"Configured {path} (API key stored at {api_key_path()}, not shown)")
        return

    if args.command == "down":
        stopped = ColabCLI(settings.colab_bin).stop(settings.colab_session)
        print(
            f"Stopped Colab session '{settings.colab_session}'."
            if stopped
            else f"No Colab session '{settings.colab_session}' was running."
        )
        return

    if args.command == "status":
        if args.host is not None or args.port is not None:
            settings = replace(
                settings,
                host=args.host or settings.host,
                port=args.port or settings.port,
            )
        ensure_loopback(settings.host)
        raise SystemExit(run_status(settings, json_output=args.json))

    if args.command == "ensure-ready":
        if args.host is not None or args.port is not None or args.model_id is not None:
            changes = {}
            if args.host is not None:
                changes["host"] = args.host
            if args.port is not None:
                changes["port"] = args.port
            if args.model_id is not None:
                changes["model_id"] = args.model_id
                profile = model_profile(args.model_id)
                if profile is not None:
                    changes["model"] = profile.hf_id
                    changes["context_tokens"] = profile.context_tokens
                    changes["output_tokens"] = profile.output_tokens
            settings = replace(settings, **changes)
        ensure_loopback(settings.host)
        if not settings.api_key:
            file_key = read_api_key_file()
            if file_key:
                settings = replace(settings, api_key=file_key)
        timeout = DEFAULT_ENSURE_READY_TIMEOUT
        env_timeout = os.getenv("FREEHOST_ENSURE_READY_TIMEOUT")
        if env_timeout:
            try:
                timeout = float(env_timeout)
            except ValueError as exc:
                raise SystemExit(f"invalid FREEHOST_ENSURE_READY_TIMEOUT '{env_timeout}'") from exc
        if args.timeout is not None:
            timeout = args.timeout
        if getattr(args, "claude_hook", False):
            if not claude_hook_applies(settings):
                raise SystemExit(0)
            rc = run_ensure_ready(settings, timeout)
            if rc != 0:
                print(
                    "FreeHost did not become ready; your prompt was not sent. "
                    "Fix the problem above and resubmit the same prompt.",
                    file=sys.stderr,
                )
                raise SystemExit(2)
            print(json.dumps({"systemMessage": "FreeHost is ready."}))
            raise SystemExit(0)
        raise SystemExit(run_ensure_ready(settings, timeout))

    if settings.runtime not in {"mock", "colab"}:
        raise SystemExit(
            f"Runtime '{settings.runtime}' is not implemented. Use mock or colab."
        )
    if args.host is not None or args.port is not None:
        settings = replace(
            settings,
            host=args.host or settings.host,
            port=args.port or settings.port,
        )
    ensure_loopback(settings.host)
    if not settings.api_key:
        file_key = read_api_key_file()
        if file_key:
            os.environ["FREEHOST_API_KEY"] = file_key
            settings = replace(settings, api_key=file_key)
        else:
            logging.getLogger("freehost").warning(
                "No FreeHost API key configured; API is open on loopback only. Run `freehost setup` to generate one."
            )
    uvicorn.run(
        "freehost.api:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        access_log=True,
    )


if __name__ == "__main__":
    run()
