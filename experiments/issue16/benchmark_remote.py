import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

BENCH_DIR = Path("/content/freehost-bench16")
HF_HOME = BENCH_DIR / "hf"
CONFIGS = [
    {
        "label": "qwen2.5-1.5b-fp16",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "quantization": "fp16",
    },
    {
        "label": "qwen2.5-3b-fp16",
        "repo": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "quantization": "fp16",
    },
    {
        "label": "qwen2.5-3b-bnb4",
        "repo": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "quantization": "bnb-4bit",
    },
]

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

def disk_snapshot():
    usage = remote_agent.cache_usage()
    return {"cache_bytes": usage["cache_bytes"], "disk_free_bytes": usage["disk_free_bytes"]}

def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

def versions():
    import importlib.metadata as md
    out = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "huggingface_hub", "bitsandbytes", "accelerate"):
        try:
            out[name] = md.version(name)
        except Exception:
            out[name] = None
    try:
        import torch
        out["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            out["compute_capability"] = f"{major}.{minor}"
    except Exception as exc:
        out["torch_error"] = type(exc).__name__
    return out

def run_one(label, prompt, tools=None, max_tokens=96):
    request = remote_agent.ChatRequest(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        tools=tools,
    )
    events = queue.Queue()
    cancel = threading.Event()
    started = time.perf_counter()
    remote_agent._run_generation(request, events, cancel)
    text_parts = []
    stats = {}
    tool_calls = []
    while True:
        kind, value = events.get(timeout=30)
        if kind == "delta":
            text_parts.append(value)
        elif kind == "tool_calls":
            tool_calls = value
        elif kind == "done":
            stats = value
            break
        else:
            raise RuntimeError(str(value))
    return {
        "label": label,
        "text": "".join(text_parts)[:400],
        "tool_calls": len(tool_calls),
        "elapsed_s": round(time.perf_counter() - started, 3),
        "ttft_ms": stats.get("ttft_ms"),
        "decode_tokens_per_s": stats.get("decode_tokens_per_s"),
        "prompt_tokens": stats.get("prompt_tokens"),
        "completion_tokens": stats.get("completion_tokens"),
        "total_ms": stats.get("total_ms"),
    }

def main():
    before = disk_snapshot()
    started = time.perf_counter()
    remote_agent.load_model()
    state = {k: remote_agent.STATE.get(k) for k in (
        "status", "phase", "device", "gpu", "quantization", "revision",
        "artifact_bytes", "artifact_bytes_source", "cache_hit", "download_s",
        "model_load_s", "cache_bytes", "disk_free_bytes", "error",
    )}
    result = {
        "versions": versions(),
        "state": state,
        "disk_before": before,
        "peak_rss_after_load_bytes": peak_rss_bytes(),
        "wall_s": round(time.perf_counter() - started, 3),
        "generations": [],
    }
    if state["status"] != "ready":
        print("FREEHOST_CHILD_JSON=" + json.dumps(result))
        return
    import torch
    if torch.cuda.is_available():
        result["vram_allocated_after_load_bytes"] = int(torch.cuda.max_memory_allocated())
    coding_prompt = "Write a Python function add(a, b) that returns a + b. Reply with only the code."
    for index in range(3):
        trial = run_one(f"coding-{index + 1}", coding_prompt, max_tokens=64)
        trial["check_def_add"] = "def add" in trial["text"]
        result["generations"].append(trial)
    arithmetic = run_one("arithmetic", "What is 17 + 25? Reply with only the number.", max_tokens=16)
    arithmetic["check_42"] = "42" in arithmetic["text"]
    result["generations"].append(arithmetic)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    tool_trial = run_one(
        "tool-use",
        "Call get_weather for Paris. Reply only with the tool call.",
        tools=tools,
        max_tokens=128,
    )
    tool_trial["check_tool_call"] = tool_trial["tool_calls"] >= 1
    result["generations"].append(tool_trial)
    after_disk = disk_snapshot()
    result["disk_after"] = after_disk
    result["disk_high_water_bytes"] = max(before["cache_bytes"] or 0, after_disk["cache_bytes"] or 0)
    result["peak_rss_bytes"] = peak_rss_bytes()
    if torch.cuda.is_available():
        result["vram_peak_bytes"] = int(torch.cuda.max_memory_allocated())
    print("FREEHOST_CHILD_JSON=" + json.dumps(result))

main()
"""


def incomplete_count(hf_home):
    total = 0
    for path in Path(hf_home).rglob("*.incomplete"):
        total += 1
        _ = path
    return total


def interrupt_probe():
    probe_home = BENCH_DIR / "hf-probe"
    probe_home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HF_HOME"] = str(probe_home)
    env["PYTHONUNBUFFERED"] = "1"
    code = (
        "from huggingface_hub import snapshot_download;"
        f"snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', "
        f"revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', cache_dir='{probe_home}/hub')"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(4)
    proc.kill()
    proc.wait(timeout=30)
    return {
        "interrupted_after_s": 4,
        "incomplete_files_after_kill": incomplete_count(probe_home),
        "probe_cache_isolated": True,
    }


def run_child(config):
    if config["quantization"].startswith("bnb"):
        probe = subprocess.run(
            [sys.executable, "-c", "import bitsandbytes"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if probe.returncode != 0:
            print(f"installing bitsandbytes for {config['label']}...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-input", "bitsandbytes"],
                timeout=900,
                check=False,
            )
    config_home = BENCH_DIR / f"hf-{config['label']}"
    env = dict(os.environ)
    env.update(
        {
            "HF_HOME": str(config_home),
            "FREEHOST_MODEL": config["repo"],
            "FREEHOST_QUANTIZATION": config["quantization"],
            "FREEHOST_MODEL_REVISION": config["revision"],
            "FREEHOST_CACHE_MAX_BYTES": str(30 * 1024**3),
            "FREEHOST_DISK_RESERVE_BYTES": str(2 * 1024**3),
            "FREEHOST_INFERENCE_TOKEN": "bench-token-that-is-long-enough-1234",
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", CHILD_CODE],
            env=env,
            capture_output=True,
            text=True,
            timeout=1200,
        )
    except subprocess.TimeoutExpired:
        return {
            "label": config["label"],
            "config": config,
            "child_wall_s": round(time.perf_counter() - started, 3),
            "returncode": None,
            "state": {"status": "timeout"},
            "error_tail": "child exceeded 1200s limit",
        }
    elapsed = round(time.perf_counter() - started, 3)
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("FREEHOST_CHILD_JSON="):
            payload = json.loads(line[len("FREEHOST_CHILD_JSON="):])
    if payload is None:
        payload = {
            "state": {"status": "child_failed"},
            "error_tail": (proc.stderr or proc.stdout)[-1500:],
        }
    payload["label"] = config["label"]
    payload["config"] = config
    payload["child_wall_s"] = elapsed
    payload["returncode"] = proc.returncode
    return payload


def main():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    results = {"configs": [], "recovery": {}}
    try:
        results["recovery"] = interrupt_probe()
    except Exception as exc:
        results["recovery"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    print("recovery probe:", json.dumps(results["recovery"]), flush=True)
    for config in CONFIGS:
        for phase in ("cold", "warm"):
            print(f"running {config['label']} {phase}", flush=True)
            run = run_child(config)
            run["phase"] = phase
            results["configs"].append(run)
            print(
                f"done {config['label']} {phase}: status={run.get('state', {}).get('status')} "
                f"load_s={run.get('state', {}).get('model_load_s')} "
                f"download_s={run.get('state', {}).get('download_s')} "
                f"cache_hit={run.get('state', {}).get('cache_hit')}",
                flush=True,
            )
            (BENCH_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("FREEHOST_BENCH_JSON=" + json.dumps(results))


if __name__ == "__main__":
    main()
