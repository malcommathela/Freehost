import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from freehost.colab import ColabCLI, redact

SESSION = "freehost-bench16"
REMOTE_DIR = "/content/freehost-bench16"


def fetch_checkpoint(cli, session: str, here: Path) -> None:
    code = (
        "import json\n"
        "from pathlib import Path\n"
        f"path = Path({str(Path(REMOTE_DIR) / 'results.json')!r})\n"
        "if path.exists():\n"
        "    print('FREEHOST_CHECKPOINT_JSON=' + json.dumps(json.loads(path.read_text())))\n"
    )
    try:
        result = cli.exec_python(session, code, timeout=120.0)
    except Exception:
        return
    for line in (result.stdout or "").splitlines():
        if line.startswith("FREEHOST_CHECKPOINT_JSON="):
            payload = line[len("FREEHOST_CHECKPOINT_JSON="):]
            try:
                parsed = json.loads(payload)
            except ValueError:
                print("remote checkpoint was not valid JSON; not overwriting local results")
                return
            (here / "results.json").write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
            print(f"retrieved remote checkpoint to {here / 'results.json'}")
            return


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
        try:
            result = cli.exec_python(args.session, code, timeout=7800.0)
        except Exception:
            fetch_checkpoint(cli, args.session, here)
            raise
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
        if args.keep_session:
            print("session kept (--keep-session)")
        elif session.reused:
            print("pre-existing session left running (not created by this invocation)")
        else:
            stopped = cli.stop(args.session)
            print(f"session cleanup: stopped={stopped}")


if __name__ == "__main__":
    raise SystemExit(main())
