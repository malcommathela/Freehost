from __future__ import annotations

import json
import resource
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROMPT = "Write a haiku about remote storage."
OUT = "/content/exp14/results-baseline.json"


def bench_once(model, tok, trials=3, max_new=32):
    import torch
    rows = []
    for _ in range(trials):
        ids = tok(PROMPT, return_tensors="pt").to("cuda")
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        first_at = None
        count = 0
        from transformers import TextIteratorStreamer
        from threading import Thread
        streamer_obj = TextIteratorStreamer(tok, skip_prompt=True)
        gen_kwargs = dict(**ids, max_new_tokens=max_new, do_sample=False)
        thread = Thread(target=lambda: model.generate(**gen_kwargs, streamer=streamer_obj))
        thread.start()
        pieces = []
        for piece in streamer_obj:
            if first_at is None:
                first_at = time.perf_counter()
            pieces.append(piece)
            count += 1
        thread.join()
        end = time.perf_counter()
        ttft = (first_at or end) - start
        decode_span = max(end - (first_at or start), 1e-9)
        rows.append({
            "ttft_s": round(ttft, 4),
            "decode_tokens_per_s": round(count / decode_span, 3),
            "tokens_streamed_pieces": count,
            "total_s": round(end - start, 4),
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
            "text_prefix": "".join(pieces)[:120],
        })
    return rows


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = {"model": MODEL, "revision": REVISION, "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "phases": {}}
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16).to("cuda").eval()
    out["phases"]["cold_load_s"] = round(time.perf_counter() - t0, 4)
    out["phases"]["cold_trials"] = bench_once(model, tok, trials=3)
    del model
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16).to("cuda").eval()
    out["phases"]["warm_load_s"] = round(time.perf_counter() - t0, 4)
    out["phases"]["warm_trials"] = bench_once(model, tok, trials=3)
    text = json.dumps(out, indent=2)
    print(text)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
