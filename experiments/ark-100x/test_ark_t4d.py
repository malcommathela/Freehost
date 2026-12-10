from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer

CKPT = "/content/ark-2b"
OUT = Path("/content/ark14/raw/ark-t4d.json")
results: dict = {"phases": {}}


def record(name: str, fn):
    t0 = time.perf_counter()
    try:
        value = fn()
        results["phases"][name] = {"ok": True, "elapsed_s": round(time.perf_counter() - t0, 3), "result": value}
    except Exception as exc:
        results["phases"][name] = {"ok": False, "elapsed_s": round(time.perf_counter() - t0, 3), "error_type": type(exc).__name__, "error": str(exc)[:800], "traceback_tail": traceback.format_exc()[-1800:]}
    print(json.dumps({name: results["phases"][name]}, indent=2)[:2600], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> int:
    import fla.ops.ark.log_state_recurrence.chunk_fwd as cf
    import fla.ops.ark.packed_forgetting_attention.packed_causal as pc
    from fla.models.ark import ArkForCausalLM

    pc._packed_attention_device_profile = lambda device: "H100"
    orig_meta = pc._packed_attention_fwd_launch_meta

    def small_meta(**kw):
        return pc._packed_attention_launch_meta(block_q=16, block_k=16, num_warps=2, num_stages=1, block_d=kw["block_d"], block_dv=kw["block_dv"])

    pc._packed_attention_fwd_launch_meta = small_meta
    cf._validate_prefill_support = lambda *a, **k: None
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = ArkForCausalLM.from_pretrained(CKPT, torch_dtype=torch.float32).to("cuda").eval()
    prompt = "The capital of France is"
    enc = tok(prompt, return_tensors="pt").to("cuda")

    def gen(prompt_text: str, prompt_tokens: int, gen_tokens: int):
        ids = tok(prompt_text, return_tensors="pt")["input_ids"][:, :prompt_tokens].to("cuda")
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(input_ids=ids, max_new_tokens=gen_tokens, do_sample=False)
        elapsed = time.perf_counter() - t0
        return {"prompt_tokens": int(ids.shape[1]), "gen_tokens": gen_tokens, "elapsed_s": round(elapsed, 3), "text": tok.decode(out[0, int(ids.shape[1]):], skip_special_tokens=True)[:300], "vram_bytes": int(torch.cuda.max_memory_allocated())}

    record("fp32_generate_small_tiles", lambda: gen(prompt, 16, 16))
    torch.cuda.empty_cache()
    record("fp32_generate_256prompt", lambda: gen("Write a function that sorts a list in Python. " * 60, 256, 32))
    print(json.dumps(results, indent=2)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
