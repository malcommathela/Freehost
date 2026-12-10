from __future__ import annotations

import json
import resource
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROMPT = "Write a haiku about remote storage."
OUT = Path("/content/exp14/raw/results-baseline-cpu.json")


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out: dict = {"model": MODEL, "revision": REVISION, "torch": torch.__version__, "device": "cpu", "phases": {}}
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32).to("cpu").eval()
    out["phases"]["cold_load_s"] = round(time.perf_counter() - t0, 3)
    rows = []
    for _ in range(3):
        ids = tok(PROMPT, return_tensors="pt")
        start = time.perf_counter()
        gen = model.generate(**ids, max_new_tokens=8, do_sample=False)
        end = time.perf_counter()
        rows.append({
            "total_s": round(end - start, 3),
            "decode_tokens_per_s_approx": round(8 / max(end - start, 1e-9), 3),
            "output_tokens": int(gen.shape[1] - ids["input_ids"].shape[1]),
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
            "text": tok.decode(gen[0], skip_special_tokens=True)[:200],
        })
    out["phases"]["trials"] = rows
    del model
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32).to("cpu").eval()
    out["phases"]["warm_load_s"] = round(time.perf_counter() - t0, 3)
    text = json.dumps(out, indent=2)
    print(text, flush=True)
    OUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
