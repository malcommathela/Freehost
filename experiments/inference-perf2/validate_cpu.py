import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ.setdefault("FREEHOST_INFERENCE_TOKEN", "validate-token-that-is-long-enough")
os.environ.setdefault("FREEHOST_SKIP_MODEL_LOAD", "1")

import queue as queue_module

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config

from freehost import remote_agent


def build_tiny_model(tokenizer):
    torch.manual_seed(1234)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    model = AutoModelForCausalLM.from_config(config)
    model.eval()
    return model


def run_generation(model, tokenizer, messages, max_tokens=48, temperature=0):
    remote_agent._MODEL = model
    remote_agent._TOKENIZER = tokenizer
    request = remote_agent.ChatRequest(
        model=remote_agent.MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    out = queue_module.Queue()
    cancel = threading.Event()
    started = time.perf_counter()
    remote_agent._run_generation_locked(request, out, cancel)
    elapsed = time.perf_counter() - started
    text = []
    stats = {}
    while True:
        kind, value = out.get(timeout=30)
        if kind == "delta":
            text.append(value)
        elif kind == "done":
            stats = value
            break
        elif kind == "error":
            raise RuntimeError(value)
    return "".join(text), stats, elapsed


def reset_prefix():
    remote_agent._PREFIX_CACHE["token_ids"] = []
    remote_agent._PREFIX_CACHE["cache"] = None


def main():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = build_tiny_model(tokenizer)
    repeating = (
        "def process(value):\n    step_one = value + 1\n    step_two = step_one * 2\n"
        "    return step_two\n\n"
        "def process(value):\n    step_one = value + 1\n    step_two = step_one * 2\n"
        "    return step_two\n"
    )
    messages = [
        {"role": "system", "content": ("Background reference text. " * 400) + repeating},
        {"role": "user", "content": "Continue the def process function pattern exactly."},
    ]
    results = {}
    remote_agent.PREFIX_CACHE_MIN_TOKENS = 32
    for name, lookup, prefix in (
        ("baseline", 0, False),
        ("prompt_lookup", 5, False),
        ("prefix_cache", 0, True),
        ("lookup_and_prefix_miss", 5, True),
    ):
        remote_agent.PROMPT_LOOKUP_TOKENS = lookup
        remote_agent.PREFIX_CACHE_ENABLED = prefix
        reset_prefix()
        text, stats, elapsed = run_generation(model, tokenizer, messages)
        results[name] = {"text": text, "elapsed_s": round(elapsed, 3), "stats": stats}
        text2, stats2, elapsed2 = run_generation(model, tokenizer, messages)
        results[name + "_repeat"] = {
            "text": text2,
            "elapsed_s": round(elapsed2, 3),
            "stats": stats2,
            "same_as_first": text2 == text,
        }
    followup = messages + [
        {"role": "assistant", "content": results["baseline"]["text"]},
        {"role": "user", "content": "Continue with one more line."},
    ]
    remote_agent.PROMPT_LOOKUP_TOKENS = 0
    remote_agent.PREFIX_CACHE_ENABLED = True
    reset_prefix()
    run_generation(model, tokenizer, messages)
    text3, stats3, elapsed3 = run_generation(model, tokenizer, followup)
    results["prefix_followup"] = {"text": text3, "elapsed_s": round(elapsed3, 3), "stats": stats3}
    remote_agent.PREFIX_CACHE_ENABLED = False
    reset_prefix()
    text4, stats4, elapsed4 = run_generation(model, tokenizer, followup)
    results["noprefix_followup"] = {"text": text4, "elapsed_s": round(elapsed4, 3), "stats": stats4}
    results["followup_text_equal"] = text3 == text4
    results["baseline_vs_lookup_equal"] = results["baseline"]["text"] == results["prompt_lookup"]["text"]
    results["baseline_vs_prefix_equal"] = results["baseline"]["text"] == results["prefix_cache"]["text"]
    print(json.dumps(results, indent=2, ensure_ascii=False))
    out_path = os.path.join(os.path.dirname(__file__), "cpu-validation-results.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
