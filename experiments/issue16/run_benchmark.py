import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from freehost.colab import ColabCLI, redact

SESSION = "freehost-bench16"
REMOTE_DIR = "/content/freehost-bench16"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--session", default=SESSION)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cli = ColabCLI("colab")
    print("version:", cli.require_installed())
    print("auth:", cli.auth_state())
    session = None
    for attempt in range(3):
        try:
            session = cli.ensure_session(args.session, "T4")
            break
        except Exception as exc:
            print(f"session attempt {attempt + 1} failed: {exc}")
            if attempt == 2:
                raise
            time.sleep(30)
    print("session:", session.name, "reused" if session.reused else "created")
    try:
        cli.exec_shell(args.session, f"mkdir -p {REMOTE_DIR} && chmod 700 {REMOTE_DIR}", timeout=60.0)
        cli.upload(args.session, str(here.parent.parent / "src" / "freehost" / "remote_agent.py"), f"{REMOTE_DIR}/remote_agent.py")
        code = (here / "benchmark_remote.py").read_text(encoding="utf-8")
        cli.upload(args.session, str(here / "benchmark_remote.py"), f"{REMOTE_DIR}/benchmark_remote.py")
        result = cli.exec_python(args.session, code, timeout=2400.0)
        payload = None
        for line in (result.stdout or "").splitlines():
            if line.startswith("FREEHOST_BENCH_JSON="):
                payload = json.loads(line[len("FREEHOST_BENCH_JSON="):])
        if payload is None:
            print(redact(result.output)[-3000:])
            raise SystemExit("benchmark returned no JSON payload")
        text = json.dumps(payload, indent=2)
        assert "bench-token" not in text
        (here / "results.json").write_text(text + "\n", encoding="utf-8")
        for run in payload["configs"]:
            state = run.get("state") or {}
            print(
                f"{run.get('label')} {run.get('phase')}: status={state.get('status')} "
                f"load_s={state.get('model_load_s')} download_s={state.get('download_s')} "
                f"cache_hit={state.get('cache_hit')} quantization={state.get('quantization')}"
            )
            for gen in run.get("generations") or []:
                print(
                    f"  {gen.get('label')}: ttft_ms={gen.get('ttft_ms')} "
                    f"decode_tps={gen.get('decode_tokens_per_s')} "
                    f"tokens={gen.get('completion_tokens')} tool_calls={gen.get('tool_calls')}"
                )
        print(f"wrote {here / 'results.json'}")
        return 0
    finally:
        if not args.keep_session:
            stopped = cli.stop(args.session)
            print(f"session cleanup: stopped={stopped}")
        else:
            print("session kept (--keep-session)")


if __name__ == "__main__":
    raise SystemExit(main())
