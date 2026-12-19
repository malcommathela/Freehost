import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BENCH_DIR = Path("/content/freehost-perf2")
BASELINE_URL = "https://raw.githubusercontent.com/malcommathela/Freehost/main/src/freehost/remote_agent.py"
OPTIMIZED_URL = "https://raw.githubusercontent.com/malcommathela/Freehost/feat/inference-performance-2/src/freehost/remote_agent.py"
REPO = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"

CHILD_CODE = r'''
import hashlib
import json
import os
import queue
import resource
import sys
import threading
import time
import concurrent.futures

agent_dir = os.environ["AGENT_DIR"]
sys.path.insert(0, agent_dir)
os.environ.setdefault("FREEHOST_INFERENCE_TOKEN", "bench-token-that-is-long-enough-1234")
import remote_agent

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

def run_one(label, messages, tools=None, max_tokens=96, temperature=0.0):
    request = remote_agent.ChatRequest(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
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
        kind, value = events.get(timeout=120)
        if kind == "delta":
            text_parts.append(value)
        elif kind == "tool_calls":
            tool_calls = value
        elif kind == "done":
            stats = value
            break
        else:
            raise RuntimeError(str(value))
    text = "".join(text_parts)
    return {
        "label": label,
        "text_sha": hashlib.sha256(text.encode()).hexdigest()[:16],
        "text_len": len(text),
        "tool_calls": len(tool_calls),
        "elapsed_s": round(time.perf_counter() - started, 3),
        "ttft_ms": stats.get("ttft_ms"),
        "decode_tokens_per_s": stats.get("decode_tokens_per_s"),
        "prompt_tokens": stats.get("prompt_tokens"),
        "cached_prompt_tokens": stats.get("cached_prompt_tokens"),
        "prompt_lookup_tokens": stats.get("prompt_lookup_tokens"),
        "completion_tokens": stats.get("completion_tokens"),
        "total_ms": stats.get("total_ms"),
    }

def long_system(chars=12000):
    paragraph = (
        "The FreeHost remote agent runs a Hugging Face model inside an isolated "
        "Colab runtime and exposes an OpenAI compatible chat completions API. "
        "Requests tokenize the rendered chat template, run one generation, and "
        "stream tokens back to the local client until the model stops. "
    )
    return (paragraph * (chars // len(paragraph) + 1))[:chars]

def concurrent_run():
    def task(index):
        try:
            return run_one(f"concurrent-{index}", [{"role": "user", "content": "Write a Python function add(a, b) that returns a + b. Reply with only the code."}], max_tokens=64)
        except Exception as exc:
            return {"label": f"concurrent-{index}", "error": f"{type(exc).__name__}: {exc}"[:200]}
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(task, range(4)))
    return {"wall_s": round(time.perf_counter() - started, 3), "runs": results}

def main():
    started = time.perf_counter()
    remote_agent.load_model()
    state = {k: remote_agent.STATE.get(k) for k in (
        "status", "phase", "device", "gpu", "quantization", "revision",
        "artifact_bytes", "artifact_bytes_source", "cache_hit", "download_s",
        "model_load_s", "cache_bytes", "disk_free_bytes", "error",
        "vram_total_mb", "vram_used_mb",
    )}
    result = {
        "versions": versions(),
        "state": state,
        "rss_after_load_bytes": peak_rss_bytes(),
        "wall_s": round(time.perf_counter() - started, 3),
        "generations": [],
    }
    if state["status"] != "ready":
        print("FREEHOST_CHILD_JSON=" + json.dumps(result))
        return
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        result["vram_after_load_bytes"] = int(torch.cuda.max_memory_allocated())
    coding = [{"role": "user", "content": "Write a Python function add(a, b) that returns a + b. Reply with only the code."}]
    result["generations"].append(run_one("coding-1", coding, max_tokens=64))
    result["generations"].append(run_one("coding-2-repeat", coding, max_tokens=64))
    long_messages = [
        {"role": "system", "content": long_system()},
        {"role": "user", "content": "Summarize the system instructions in exactly two sentences."},
    ]
    result["generations"].append(run_one("long-1", long_messages, max_tokens=96))
    result["generations"].append(run_one("long-2-repeat", long_messages, max_tokens=96))
    repeat_code = [{"role": "user", "content": "Repeat this code exactly: def f(x):\n    return x + 1\ndef g(y):\n    return f(y) * 2\ndef h(z):\n    return g(z) - 3"}]
    result["generations"].append(run_one("repeat-code", repeat_code, max_tokens=96))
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
    tool_messages = [{"role": "user", "content": "Call get_weather for Paris. Reply only with the tool call."}]
    result["generations"].append(run_one("tool-use", tool_messages, tools=tools, max_tokens=128))
    sampled = run_one("sampled-arithmetic", [{"role": "user", "content": "What is 17 + 25? Reply with only the number."}], max_tokens=16, temperature=0.7)
    result["generations"].append(sampled)
    result["concurrent"] = concurrent_run()
    result["peak_rss_bytes"] = peak_rss_bytes()
    if torch.cuda.is_available():
        result["vram_peak_bytes"] = int(torch.cuda.max_memory_allocated())
    print("FREEHOST_CHILD_JSON=" + json.dumps(result))

main()
'''


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        dest.write_bytes(response.read())
    return dest


def run_child(variant, phase, hf_home):
    agent_dir = BENCH_DIR / variant
    child = BENCH_DIR / "child.py"
    env = dict(os.environ)
    env.update(
        {
            "AGENT_DIR": str(agent_dir),
            "HF_HOME": str(hf_home),
            "FREEHOST_MODEL": REPO,
            "FREEHOST_MODEL_REVISION": REVISION,
            "FREEHOST_QUANTIZATION": "fp16",
            "FREEHOST_EXPECTED_ARTIFACT_BYTES": "6183464935",
            "FREEHOST_CACHE_MAX_BYTES": str(30 * 1024**3),
            "FREEHOST_DISK_RESERVE_BYTES": str(2 * 1024**3),
            "FREEHOST_INFERENCE_TOKEN": "bench-token-that-is-long-enough-1234",
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(child)],
            env=env,
            capture_output=True,
            text=True,
            timeout=2400,
        )
    except subprocess.TimeoutExpired:
        return {"variant": variant, "phase": phase, "state": {"status": "timeout"}}
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("FREEHOST_CHILD_JSON="):
            payload = json.loads(line[len("FREEHOST_CHILD_JSON="):])
    if payload is None:
        payload = {
            "state": {"status": "child_failed"},
            "error_tail": (proc.stderr or proc.stdout)[-2000:],
        }
    payload["variant"] = variant
    payload["phase"] = phase
    payload["child_wall_s"] = round(time.perf_counter() - started, 3)
    payload["returncode"] = proc.returncode
    return payload


def main():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    (BENCH_DIR / "child.py").write_text(CHILD_CODE, encoding="utf-8")
    fetch(BASELINE_URL, BENCH_DIR / "baseline" / "remote_agent.py")
    fetch(OPTIMIZED_URL, BENCH_DIR / "optimized" / "remote_agent.py")
    only = os.environ.get("BENCH_ONLY", "")
    results = {"repo": REPO, "revision": REVISION, "runs": []}
    existing = BENCH_DIR / "results.json"
    if only and existing.exists():
        results = json.loads(existing.read_text())
    for variant in ("baseline", "optimized"):
        hf_home = BENCH_DIR / f"hf-{variant}"
        if hf_home.exists() and (not only or only == f"{variant}:cold"):
            shutil.rmtree(hf_home)
        for phase in ("cold", "warm"):
            if only and only != f"{variant}:{phase}":
                continue
            results["runs"] = [
                run
                for run in results["runs"]
                if not (run.get("variant") == variant and run.get("phase") == phase)
            ]
            print(f"running {variant} {phase}", flush=True)
            run = run_child(variant, phase, hf_home)
            state = run.get("state") or {}
            print(
                f"done {variant} {phase}: status={state.get('status')} "
                f"load_s={state.get('model_load_s')} download_s={state.get('download_s')} "
                f"cache_hit={state.get('cache_hit')} src={state.get('artifact_bytes_source')}",
                flush=True,
            )
            results["runs"].append(run)
            (BENCH_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("FREEHOST_BENCH_JSON=" + json.dumps(results))


if __name__ == "__main__":
    main()
