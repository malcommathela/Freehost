from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer

CKPT = "/content/ark-2b"
OUT = Path("/content/ark14/raw/ark-t4-results.json")
results: dict = {"phases": {}}


def record(name: str, fn):
    t0 = time.perf_counter()
    try:
        value = fn()
        results["phases"][name] = {"ok": True, "elapsed_s": round(time.perf_counter() - t0, 3), "result": value}
    except Exception as exc:
        results["phases"][name] = {"ok": False, "elapsed_s": round(time.perf_counter() - t0, 3), "error_type": type(exc).__name__, "error": str(exc)[:600], "traceback_tail": traceback.format_exc()[-1200:]}
    print(json.dumps({name: results["phases"][name]}, indent=2)[:2000], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> int:
    from fla.models.ark import ArkForCausalLM
    from fla.models.ark.ark_cache import StaticArkCache

    tok = AutoTokenizer.from_pretrained(CKPT)
    results["tokenizer_files"] = sorted(p.name for p in Path(CKPT).iterdir())
    t0 = time.perf_counter()
    model = ArkForCausalLM.from_pretrained(CKPT, torch_dtype=torch.bfloat16).to("cuda").eval()
    results["load_s"] = round(time.perf_counter() - t0, 3)
    results["vram_after_load_bytes"] = int(torch.cuda.max_memory_allocated())
    prompt = "The capital of France is"
    enc = tok(prompt, return_tensors="pt").to("cuda")
    print("loaded", results["load_s"], "prompt_tokens", int(enc["input_ids"].shape[1]), flush=True)

    def direct():
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=16, do_sample=False)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return {"text": text, "vram_bytes": int(torch.cuda.max_memory_allocated())}

    record("A_direct_generate", direct)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def patched_gate():
        import fla.ops.ark.log_state_recurrence.chunk_fwd as cf

        cf._validate_prefill_support = lambda *a, **k: None
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=16, do_sample=False)
        return {"text": tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)}

    record("B_generate_validation_bypassed", patched_gate)

    def decode_seeded():
        cache = StaticArkCache(model.config, batch_size=1, max_cache_len=4096, device="cuda", dtype=torch.bfloat16)
        for st in cache.states:
            st._initialized = True
        ids = enc["input_ids"][0].tolist()
        generated = []
        step_times = []
        with torch.inference_mode():
            for pos, token_id in enumerate(ids):
                t1 = time.perf_counter()
                out = model(input_ids=torch.tensor([[token_id]], device="cuda"), past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                step_times.append(round(time.perf_counter() - t1, 4))
                nxt = int(torch.argmax(out.logits[0, -1]).item())
                if pos == len(ids) - 1:
                    generated.append(nxt)
            for _ in range(31):
                t1 = time.perf_counter()
                out = model(input_ids=torch.tensor([[generated[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                step_times.append(round(time.perf_counter() - t1, 4))
                generated.append(int(torch.argmax(out.logits[0, -1]).item()))
        return {
            "prefill_via_decode_steps": len(ids),
            "generated_tokens": len(generated),
            "text": tok.decode(generated, skip_special_tokens=True),
            "step_times_s_first5": step_times[:5],
            "step_times_s_median": sorted(step_times)[len(step_times) // 2] if step_times else None,
            "vram_bytes": int(torch.cuda.max_memory_allocated()),
        }

    record("C_decode_seeded_token_loop", decode_seeded)
    print(json.dumps(results, indent=2)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
