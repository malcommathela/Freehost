import json
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH_DIR = Path("/content/freehost-bench16")
PROBE_HOME = BENCH_DIR / "hf-cpu-probe"
REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

os.environ["HF_HOME"] = str(PROBE_HOME)
os.environ["FREEHOST_MODEL"] = REPO
os.environ["FREEHOST_MODEL_REVISION"] = REVISION
os.environ["FREEHOST_CACHE_MAX_BYTES"] = str(20 * 1024**3)
os.environ["FREEHOST_DISK_RESERVE_BYTES"] = str(2 * 1024**3)
os.environ["FREEHOST_INFERENCE_TOKEN"] = "bench-token-that-is-long-enough-1234"
sys.path.insert(0, str(BENCH_DIR))


def incomplete_count():
    return len(list(PROBE_HOME.rglob("*.incomplete")))


def main():
    result = {"device": "cpu-session", "repo": REPO, "pinned_revision": REVISION}
    PROBE_HOME.mkdir(parents=True, exist_ok=True)
    code = (
        "from huggingface_hub import snapshot_download;"
        f"snapshot_download('{REPO}', revision='{REVISION}', cache_dir='{PROBE_HOME}/hub')"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(4)
    proc.kill()
    proc.wait(timeout=30)
    result["interrupted_download"] = {
        "interrupted_after_s": 4,
        "incomplete_files_after_kill": incomplete_count(),
    }
    print("interruption probe:", json.dumps(result["interrupted_download"]), flush=True)

    import remote_agent

    started = time.perf_counter()
    sha, artifact = remote_agent.resolve_model_metadata(REPO, REVISION)
    result["resolved"] = {
        "sha": sha,
        "sha_matches_pin": sha == REVISION,
        "artifact_bytes": artifact,
        "resolve_s": round(time.perf_counter() - started, 3),
    }
    started = time.perf_counter()
    snapshot, hit = remote_agent.ensure_snapshot(REPO, sha, artifact)
    result["cold_acquire"] = {
        "cache_hit": hit,
        "acquire_s": round(time.perf_counter() - started, 3),
        "snapshot": str(snapshot),
        "verify_problems": remote_agent.verify_snapshot(snapshot),
        "incomplete_after": incomplete_count(),
    }
    print("cold acquire:", json.dumps(result["cold_acquire"]), flush=True)
    started = time.perf_counter()
    snapshot2, hit2 = remote_agent.ensure_snapshot(REPO, sha, artifact)
    result["warm_acquire"] = {
        "cache_hit": hit2,
        "acquire_s": round(time.perf_counter() - started, 3),
        "same_snapshot": str(snapshot2) == str(snapshot),
    }
    other = PROBE_HOME / "hub" / remote_agent.repo_cache_dirname("org/other-model") / "snapshots" / "rev1"
    other.mkdir(parents=True, exist_ok=True)
    (other / "config.json").write_text("{}", encoding="utf-8")
    (other / "model.safetensors").write_bytes(b"x" * 64)
    pruned = remote_agent.prune_cache(active_repo=REPO, max_bytes=0)
    result["prune"] = {
        "deleted": pruned["deleted"],
        "protected_active_survives": snapshot.exists(),
        "other_deleted": not other.parent.parent.exists(),
        "error": pruned.get("error"),
    }
    result["cache_usage"] = remote_agent.cache_usage()
    print("warm+prune:", json.dumps(result["warm_acquire"]), json.dumps(result["prune"]), flush=True)

    import queue
    import threading

    remote_agent.load_model()
    result["load_state"] = {
        key: remote_agent.STATE.get(key)
        for key in ("status", "phase", "device", "revision", "cache_hit", "download_s", "model_load_s", "error")
    }
    if result["load_state"]["status"] == "ready":
        request = remote_agent.ChatRequest(
            messages=[{"role": "user", "content": "Write a Python function add(a, b) that returns a + b. Reply with only the code."}],
            max_tokens=64,
            temperature=0.0,
        )
        events: queue.Queue = queue.Queue()
        remote_agent._run_generation(request, events, threading.Event())
        text_parts = []
        stats = {}
        while True:
            kind, value = events.get(timeout=600)
            if kind == "delta":
                text_parts.append(value)
            elif kind == "done":
                stats = value
                break
            else:
                raise RuntimeError(str(value))
        text = "".join(text_parts)
        result["generation"] = {
            "text": text[:400],
            "check_def_add": "def add" in text,
            "ttft_ms": stats.get("ttft_ms"),
            "decode_tokens_per_s": stats.get("decode_tokens_per_s"),
            "completion_tokens": stats.get("completion_tokens"),
        }
    import importlib.metadata as md

    result["versions"] = {
        "python": sys.version.split()[0],
        **{
            name: (md.version(name) if _has(name) else None)
            for name in ("torch", "transformers", "huggingface_hub")
        },
    }
    print("FREEHOST_CPU_PROBE_JSON=" + json.dumps(result))


def _has(name):
    import importlib.metadata as md

    try:
        md.version(name)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
