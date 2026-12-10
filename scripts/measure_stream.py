#!/usr/bin/env python3
"""Measure incremental streaming through a FreeHost /v1/chat/completions endpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx


class StreamError(Exception):
    pass


def consume(lines):
    chunks: list[float] = []
    pieces: list[str] = []
    metrics = None
    finish_reason = None
    for line in lines:
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        event = json.loads(data)
        error = event.get("error")
        if error:
            if isinstance(error, dict):
                error = error.get("message") or "stream failed"
            raise StreamError(str(error))
        choice = (event.get("choices") or [{}])[0]
        text = (choice.get("delta") or {}).get("content")
        if text:
            chunks.append(time.perf_counter())
            pieces.append(text)
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
        if event.get("freehost"):
            metrics = event["freehost"]
    return chunks, pieces, finish_reason, metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8787")
    parser.add_argument("--model", default="qwen2.5-1.5b-instruct")
    parser.add_argument("--prompt", default="In one short paragraph, explain what a GPU is.")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "stream": True,
        "temperature": 0.2,
    }
    started = time.perf_counter()
    chunks: list[float] = []
    pieces: list[str] = []
    metrics = None
    finish_reason = None

    with httpx.Client(timeout=args.timeout) as client:
        with client.stream(
            "POST", f"{args.base_url}/v1/chat/completions", json=payload
        ) as response:
            if response.status_code != 200:
                print(response.read().decode("utf-8", errors="replace"))
                return 1
            try:
                chunks, pieces, finish_reason, metrics = consume(
                    response.iter_lines()
                )
            except StreamError as exc:
                print(f"stream error: {exc}", file=sys.stderr)
                return 1

    finished = time.perf_counter()
    text = "".join(pieces)
    decode_seconds = (chunks[-1] - chunks[0]) if len(chunks) > 1 else 0.0
    summary = {
        "model": args.model,
        "ttft_ms": round((chunks[0] - started) * 1000, 1) if chunks else None,
        "total_ms": round((finished - started) * 1000, 1),
        "chunks": len(chunks),
        "characters": len(text),
        "approx_tokens": max(1, len(text) // 4),
        "approx_tokens_per_s": round(max(1, len(text) // 4) / decode_seconds, 2)
        if decode_seconds
        else None,
        "finish_reason": finish_reason,
        "incremental": len(chunks) > 1,
        "remote_metrics": metrics,
        "response": text,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
