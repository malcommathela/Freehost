import hashlib
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ.setdefault("FREEHOST_INFERENCE_TOKEN", "validate-token-that-is-long-enough")
os.environ.setdefault("FREEHOST_SKIP_MODEL_LOAD", "1")
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(__file__), ".hf-cache"))

import queue as queue_module

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from freehost import remote_agent

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def run_generation(model, tokenizer, messages, max_tokens=48, temperature=0, tools=None, stop=None):
    remote_agent._MODEL = model
    remote_agent._TOKENIZER = tokenizer
    request = remote_agent.ChatRequest(
        model=remote_agent.MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        tools=tools,
        stop=stop,
    )
    out = queue_module.Queue()
    cancel = threading.Event()
    results = {}

    def target():
        remote_agent._run_generation(request, out, cancel)

    thread = threading.Thread(target=target)
    started = time.perf_counter()
    thread.start()
    text = []
    stats = {}
    tool_calls = []
    error = None
    while thread.is_alive() or not out.empty():
        try:
            kind, value = out.get(timeout=0.5)
        except queue_module.Empty:
            continue
        if kind == "delta":
            text.append(value)
        elif kind == "tool_calls":
            tool_calls = value
        elif kind == "done":
            stats = value
            break
        elif kind == "error":
            error = value
            break
    thread.join(timeout=120)
    results["elapsed_s"] = round(time.perf_counter() - started, 3)
    results["text"] = "".join(text)
    results["stats"] = stats
    results["tool_calls"] = tool_calls
    results["error"] = error
    results["sha"] = sha(results["text"])
    return results, cancel


def reset_prefix():
    remote_agent._PREFIX_CACHE["token_ids"] = []
    remote_agent._PREFIX_CACHE["cache"] = None


def set_mode(lookup, prefix):
    remote_agent.PROMPT_LOOKUP_TOKENS = lookup
    remote_agent.PREFIX_CACHE_ENABLED = prefix
    reset_prefix()


def main():
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.eval()
    remote_agent.PREFIX_CACHE_MIN_TOKENS = 32
    system = {"role": "system", "content": ("Repository instructions: be concise and exact. " * 60)}
    coding = [system, {"role": "user", "content": "Write a Python function add(a, b) that returns a + b. Reply with only the code."}]
    repeat_code = [
        system,
        {"role": "user", "content": "Repeat this code exactly: def f(x):\n    return x + 1\ndef g(y):\n    return f(y) * 2\ndef h(z):\n    return g(z) - 3"},
    ]
    other = [
        {"role": "system", "content": "You are a terse arithmetic assistant."},
        {"role": "user", "content": "What is 17 + 25? Reply with only the number."},
    ]
    followup = coding + [
        {"role": "assistant", "content": "def add(a, b):\n    return a + b"},
        {"role": "user", "content": "Now write subtract(a, b). Reply with only the code."},
    ]
    out = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": MODEL_ID,
        "device": "cpu",
        "checks": {},
        "runs": {},
    }

    set_mode(0, False)
    base_coding, _ = run_generation(model, tokenizer, coding)
    base_repeat, _ = run_generation(model, tokenizer, repeat_code)
    base_other, _ = run_generation(model, tokenizer, other)
    out["runs"]["baseline_coding"] = base_coding
    out["runs"]["baseline_repeat"] = base_repeat
    out["runs"]["baseline_other"] = base_other

    set_mode(5, False)
    lookup_coding, _ = run_generation(model, tokenizer, coding)
    lookup_repeat, _ = run_generation(model, tokenizer, repeat_code)
    out["checks"]["prompt_lookup_coding_equal"] = lookup_coding["sha"] == base_coding["sha"]
    out["checks"]["prompt_lookup_repeat_equal"] = lookup_repeat["sha"] == base_repeat["sha"]
    out["runs"]["lookup_repeat"] = lookup_repeat

    for value in (3, 8):
        set_mode(value, False)
        timed, _ = run_generation(model, tokenizer, repeat_code)
        out["runs"][f"lookup{value}_repeat"] = timed
        out["checks"][f"prompt_lookup{value}_repeat_equal"] = timed["sha"] == base_repeat["sha"]

    set_mode(0, True)
    run_generation(model, tokenizer, coding)
    prefix_repeat, _ = run_generation(model, tokenizer, coding)
    out["checks"]["prefix_repeat_equal"] = prefix_repeat["sha"] == base_coding["sha"]
    out["checks"]["prefix_repeat_cached_tokens"] = prefix_repeat["stats"].get("cached_prompt_tokens")
    cached = prefix_repeat["stats"].get("cached_prompt_tokens") or 0
    out["checks"]["prefix_hit_positive"] = cached > 0

    mismatch, _ = run_generation(model, tokenizer, other)
    out["checks"]["prefix_mismatch_equal_baseline"] = mismatch["sha"] == base_other["sha"]
    out["checks"]["prefix_mismatch_no_leak"] = mismatch["stats"].get("cached_prompt_tokens", 0) == 0

    same_prefix_new_user = [system, {"role": "user", "content": "What is 2 + 2? Reply with only the number."}]
    set_mode(0, False)
    base_new, _ = run_generation(model, tokenizer, same_prefix_new_user)
    set_mode(0, True)
    run_generation(model, tokenizer, coding)
    isolated, _ = run_generation(model, tokenizer, same_prefix_new_user)
    out["checks"]["same_prefix_other_conversation_equal"] = isolated["sha"] == base_new["sha"]
    out["checks"]["same_prefix_cached_tokens"] = isolated["stats"].get("cached_prompt_tokens")

    follow, _ = run_generation(model, tokenizer, followup)
    set_mode(0, False)
    base_follow, _ = run_generation(model, tokenizer, followup)
    out["checks"]["prefix_followup_equal"] = follow["sha"] == base_follow["sha"]

    set_mode(0, True)
    run_generation(model, tokenizer, coding)
    cancel_req = remote_agent.ChatRequest(
        model=remote_agent.MODEL, messages=coding, max_tokens=200, temperature=0
    )
    cancel_out = queue_module.Queue()
    cancel_event = threading.Event()
    cancel_thread = threading.Thread(
        target=remote_agent._run_generation, args=(cancel_req, cancel_out, cancel_event)
    )
    cancel_thread.start()
    time.sleep(0.4)
    cancel_event.set()
    cancel_thread.join(timeout=30)
    out["checks"]["cancelled_thread_finished"] = not cancel_thread.is_alive()
    after_cancel, _ = run_generation(model, tokenizer, coding)
    out["checks"]["after_cancel_equal_baseline"] = after_cancel["sha"] == base_coding["sha"]

    concurrent_results = {}

    def concurrent(label, messages):
        result, _ = run_generation(model, tokenizer, messages)
        concurrent_results[label] = result

    first = threading.Thread(target=concurrent, args=("coding", coding))
    second = threading.Thread(target=concurrent, args=("other", other))
    first.start()
    second.start()
    first.join(timeout=180)
    second.join(timeout=180)
    out["checks"]["conc_coding_equal"] = concurrent_results.get("coding", {}).get("sha") == base_coding["sha"]
    out["checks"]["conc_other_equal"] = concurrent_results.get("other", {}).get("sha") == base_other["sha"]

    tools = [
        {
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
        }
    ]
    tool_messages = [{"role": "user", "content": "Call get_weather for Paris. Reply only with the tool call."}]
    set_mode(5, False)
    tool_result, _ = run_generation(model, tokenizer, tool_messages, max_tokens=96, tools=tools)
    out["runs"]["tool_lookup"] = tool_result
    set_mode(0, False)
    tool_base, _ = run_generation(model, tokenizer, tool_messages, max_tokens=96, tools=tools)
    out["checks"]["tool_calls_equal"] = (
        [c["function"] for c in tool_result["tool_calls"]] == [c["function"] for c in tool_base["tool_calls"]]
    )
    out["checks"]["tool_text_equal"] = tool_result["sha"] == tool_base["sha"]

    stopped, _ = run_generation(
        model, tokenizer,
        [{"role": "user", "content": "Count from one to ten, separated by spaces."}],
        max_tokens=64, stop=["STOP"],
    )
    out["runs"]["stop_sequence"] = stopped
    out["checks"]["stop_sequence_respected"] = "STOP" not in stopped["text"]

    sampled, _ = run_generation(
        model, tokenizer, other, max_tokens=16, temperature=0.7
    )
    out["checks"]["sampled_completes"] = sampled["error"] is None and len(sampled["text"]) > 0

    bounded = len(remote_agent._PREFIX_CACHE["token_ids"]) <= remote_agent.PREFIX_CACHE_MAX_TOKENS
    out["checks"]["prefix_cache_bounded"] = bounded
    out["platform"] = sys.platform
    out_path = os.path.join(os.path.dirname(__file__), f"cpu-validation-{transformers.__version__}.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("torch", "transformers", "model", "checks")}, indent=2))
    failed = [name for name, ok in out["checks"].items() if ok is False]
    if failed:
        raise SystemExit(f"FAILED checks: {failed}")


if __name__ == "__main__":
    main()
