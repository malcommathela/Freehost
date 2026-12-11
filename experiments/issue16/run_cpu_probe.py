import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from freehost.colab import ColabCLI, redact

SESSION = "freehost-bench16"
REMOTE_DIR = "/content/freehost-bench16"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cli = ColabCLI("colab")
    print("version:", cli.require_installed())
    print("auth:", cli.auth_state())
    created = cli.session(SESSION) is None
    if created:
        proc = subprocess.run(
            ["colab", "new", "-s", SESSION],
            capture_output=True,
            text=True,
            timeout=300,
        )
        print(redact(proc.stdout + proc.stderr)[-500:])
        if "Session READY" not in (proc.stdout + proc.stderr):
            raise SystemExit("CPU session was not allocated")
    try:
        cli.exec_shell(SESSION, f"mkdir -p {REMOTE_DIR} && chmod 700 {REMOTE_DIR}", timeout=60.0)
        cli.upload(
            SESSION,
            str(here.parent.parent / "src" / "freehost" / "remote_agent.py"),
            f"{REMOTE_DIR}/remote_agent.py",
        )
        cli.upload(SESSION, str(here / "cpu_cache_probe.py"), f"{REMOTE_DIR}/cpu_cache_probe.py")
        code = (here / "cpu_cache_probe.py").read_text(encoding="utf-8")
        result = cli.exec_python(SESSION, code, timeout=2400.0)
        payload = None
        for line in (result.stdout or "").splitlines():
            if line.startswith("FREEHOST_CPU_PROBE_JSON="):
                payload = json.loads(line[len("FREEHOST_CPU_PROBE_JSON="):])
        if payload is None:
            print(redact(result.output)[-3000:])
            raise SystemExit("cpu probe returned no JSON payload")
        text = json.dumps(payload, indent=2)
        assert "bench-token" not in text
        (here / "cpu-probe-results.json").write_text(text + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2)[:4000])
        print(f"wrote {here / 'cpu-probe-results.json'}")
        return 0
    finally:
        if args.keep_session:
            print("session kept (--keep-session)")
        elif not created:
            print("pre-existing session left running (not created by this invocation)")
        else:
            stopped = cli.stop(SESSION)
            print(f"session cleanup: stopped={stopped}")


if __name__ == "__main__":
    raise SystemExit(main())
