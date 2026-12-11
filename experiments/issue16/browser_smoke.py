import json
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH_DIR = Path("/content/freehost-bench16")
HF_HOME = BENCH_DIR / "hf-smoke"
REPO = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"

CHILD_CODE = r"""
import json
import os
import queue
import resource
import sys
import threading
import time

sys.path.insert(0, "/content/freehost-bench16")
os.environ.setdefault("FREEHOST_INFERENCE_TOKEN", "bench-token-that-is-long-enough-1234")
import remote_agent

def main():
    started = time.perf_counter()
    remote_agent.load_model()
    state = {k: remote_agent.STATE.get(k) for k in (
        "status", "device", "gpu", "quantization", "revision", "cache_hit",
        "download_s", "model_load_s", "artifact_bytes", "cache_bytes", "error",
    )}
    result = {"state": state, "wall_s": round(time.perf_counter() - started, 3)}
    import torch
    if state["status"] == "ready":
        result["vram_allocated_after_load_bytes"] = int(torch.cuda.max_memory_allocated())
        request = remote_agent.ChatRequest(
            messages=[{"role": "user", "content": "Write a Python function add(a, b) that returns a + b. Reply with only the code."}],
            max_tokens=64,
            temperature=0.0,
        )
        events = queue.Queue()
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
            "text": text[:200],
            "check_def_add": "def add" in text,
            "ttft_ms": stats.get("ttft_ms"),
            "decode_tokens_per_s": stats.get("decode_tokens_per_s"),
            "completion_tokens": stats.get("completion_tokens"),
        }
        result["vram_peak_bytes"] = int(torch.cuda.max_memory_allocated())
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    import importlib.metadata as md
    result["versions"] = {}
    for name in ("torch", "transformers", "huggingface_hub", "bitsandbytes"):
        try:
            result["versions"][name] = md.version(name)
        except Exception:
            result["versions"][name] = None
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        result["versions"]["compute_capability"] = f"{major}.{minor}"
        result["versions"]["cuda"] = torch.version.cuda
    print("FREEHOST_SMOKE_JSON=" + json.dumps(result))

main()
"""


def run_config(quantization):
    env = dict(os.environ)
    env.update(
        {
            "HF_HOME": str(HF_HOME),
            "FREEHOST_MODEL": REPO,
            "FREEHOST_QUANTIZATION": quantization,
            "FREEHOST_MODEL_REVISION": REVISION,
            "FREEHOST_CACHE_MAX_BYTES": str(20 * 1024**3),
            "FREEHOST_DISK_RESERVE_BYTES": str(2 * 1024**3),
            "FREEHOST_INFERENCE_TOKEN": "bench-token-that-is-long-enough-1234",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if quantization.startswith("bnb"):
        probe = subprocess.run(
            [sys.executable, "-c", "import bitsandbytes"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if probe.returncode != 0:
            print(f"installing bitsandbytes for {quantization}...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-input", "bitsandbytes"],
                timeout=900,
                check=False,
            )
    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", CHILD_CODE],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("FREEHOST_SMOKE_JSON="):
            payload = json.loads(line[len("FREEHOST_SMOKE_JSON="):])
    if payload is None:
        payload = {"state": {"status": "child_failed"}, "error_tail": (proc.stderr or proc.stdout)[-1200:]}
    payload["quantization"] = quantization
    payload["child_wall_s"] = round(time.perf_counter() - started, 3)
    return payload


def main():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    results = {"repo": REPO, "revision": REVISION, "configs": []}
    for quantization in ("fp16", "bnb-4bit"):
        print(f"=== {quantization} ===", flush=True)
        run = run_config(quantization)
        results["configs"].append(run)
        (BENCH_DIR / "smoke-results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"done {quantization}: {json.dumps(run.get('state'))} "
            f"gen={json.dumps(run.get('generation'))} "
            f"vram_peak={run.get('vram_peak_bytes')}",
            flush=True,
        )
    print("FREEHOST_BROWSER_SMOKE_JSON=" + json.dumps(results))


if __name__ == "__main__":
    main()
