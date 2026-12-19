import argparse
import concurrent.futures
import json
import platform
import sys
import time
import urllib.request


def request_json(base_url, token, path, payload=None, method=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base_url + path,
        data=data,
        method=method or ("POST" if payload is not None else "GET"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as response:
        body = json.loads(response.read())
    return body, time.perf_counter() - started


def stream_request(base_url, token, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    ttft = None
    chunks = 0
    stats = {}
    text = []
    with urllib.request.urlopen(req, timeout=1800) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                parsed = json.loads(chunk)
            except ValueError:
                continue
            chunks += 1
            choice = (parsed.get("choices") or [{}])[0]
            delta = (choice.get("delta") or {}).get("content") or ""
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - started
                text.append(delta)
            if parsed.get("freehost"):
                stats = parsed["freehost"]
    total = time.perf_counter() - started
    return {
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "total_s": round(total, 3),
        "chunks": chunks,
        "text": "".join(text),
        "stats": stats,
    }


def wait_ready(base_url, token, timeout_s):
    started = time.perf_counter()
    last = {}
    while time.perf_counter() - started < timeout_s:
        try:
            body, _ = request_json(base_url, token, "/health")
            last = body
            if body.get("status") == "ready":
                return round(time.perf_counter() - started, 2), body
        except Exception:
            pass
        time.sleep(1.0)
    return round(time.perf_counter() - started, 2), last


def long_prefix(target_chars):
    paragraph = (
        "The FreeHost remote agent runs a Hugging Face model inside an isolated "
        "Colab runtime and exposes an OpenAI compatible chat completions API. "
        "Requests tokenize the rendered chat template, run one generation, and "
        "stream tokens back to the local client until the model stops. "
    )
    return (paragraph * (target_chars // len(paragraph) + 1))[:target_chars]


def payload(model, messages, max_tokens, stream=1):
    return {
        "model": model,
        "messages": messages,
        "stream": bool(stream),
        "max_tokens": max_tokens,
        "temperature": 0,
    }


def run_one(base_url, token, model, messages, max_tokens, stream=1):
    if stream:
        return stream_request(base_url, token, payload(model, messages, max_tokens, 1))
    body, elapsed = request_json(
        base_url, token, "/v1/chat/completions", payload(model, messages, max_tokens, 0)
    )
    choice = (body.get("choices") or [{}])[0]
    text = ((choice.get("message") or {}).get("content") or "")
    return {
        "ttft_s": None,
        "total_s": round(elapsed, 3),
        "chunks": 1,
        "text": text,
        "stats": body.get("freehost", {}),
    }


def summarize(label, result):
    stats = result.get("stats") or {}
    return {
        "label": label,
        "total_s": result["total_s"],
        "ttft_s": result["ttft_s"],
        "prompt_tokens": stats.get("prompt_tokens"),
        "cached_prompt_tokens": stats.get("cached_prompt_tokens"),
        "completion_tokens": stats.get("completion_tokens"),
        "decode_tokens_per_s": stats.get("decode_tokens_per_s"),
        "output_chars": len(result.get("text") or ""),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default="bench-results.json")
    parser.add_argument("--label", default="unknown-hardware")
    parser.add_argument("--prompt-chars", type=int, default=12000)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--load-timeout", type=float, default=1800.0)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    started = time.perf_counter()
    load_s, health = wait_ready(base, args.token, args.load_timeout)
    results = {"label": args.label, "load_wait_s": load_s, "health": health, "scenarios": {}}
    short = [{"role": "user", "content": "Write a Python function add(a, b) and a short example."}]
    results["scenarios"]["short_coldwarm_stream"] = summarize("short", run_one(base, args.token, args.model, short, args.max_tokens))
    prefix = long_prefix(args.prompt_chars)
    long_messages = [
        {"role": "system", "content": prefix},
        {"role": "user", "content": "Summarize the system instructions in exactly two sentences."},
    ]
    results["scenarios"]["long_prefix_first"] = summarize("long-first", run_one(base, args.token, args.model, long_messages, args.max_tokens))
    results["scenarios"]["long_prefix_repeat"] = summarize("long-repeat", run_one(base, args.token, args.model, long_messages, args.max_tokens))
    followup = long_messages + [
        {"role": "assistant", "content": results["scenarios"]["long_prefix_repeat"]["text"] or "ok"},
        {"role": "user", "content": "Now repeat the first sentence of your summary."},
    ]
    results["scenarios"]["long_prefix_followup"] = summarize("long-followup", run_one(base, args.token, args.model, followup, args.max_tokens))
    conc_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(run_one, base, args.token, args.model, short, args.max_tokens)
            for _ in range(args.concurrency)
        ]
        done = [f.result() for f in futures]
    conc_total = round(time.perf_counter() - conc_start, 3)
    tokens = sum((d.get("stats") or {}).get("completion_tokens") or 0 for d in done)
    results["scenarios"]["concurrent"] = {
        "concurrency": args.concurrency,
        "total_s": conc_total,
        "completion_tokens": tokens,
        "aggregate_tokens_per_s": round(tokens / conc_total, 2) if conc_total else None,
        "runs": [summarize("concurrent", d) for d in done],
    }
    repeat_messages = [{"role": "user", "content": "Repeat this code exactly: def f(x):\n    return x + 1\ndef g(y):\n    return f(y) * 2"}]
    results["scenarios"]["repeat_code"] = summarize("repeat-code", run_one(base, args.token, args.model, repeat_messages, args.max_tokens))
    results["wall_s"] = round(time.perf_counter() - started, 3)
    results["python"] = platform.python_version()
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
