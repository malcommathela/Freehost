from __future__ import annotations

import json
import statistics
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer

CKPT = "/content/ark-2b"
OUT = Path("/content/ark14/raw/ark-t4b-results.json")
results: dict = {"phases": {}}


def record(name: str, fn):
    t0 = time.perf_counter()
    try:
        value = fn()
        results["phases"][name] = {"ok": True, "elapsed_s": round(time.perf_counter() - t0, 3), "result": value}
    except Exception as exc:
        results["phases"][name] = {"ok": False, "elapsed_s": round(time.perf_counter() - t0, 3), "error_type": type(exc).__name__, "error": str(exc)[:800], "traceback_tail": traceback.format_exc()[-1600:]}
    print(json.dumps({name: results["phases"][name]}, indent=2)[:2500], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> int:
    from fla.models.ark import ArkForCausalLM
    from fla.models.ark.ark_cache import StaticArkCache
    from fla.ops.ark.state import LogArkState

    tok = AutoTokenizer.from_pretrained(CKPT)
    model = ArkForCausalLM.from_pretrained(CKPT, torch_dtype=torch.bfloat16).to("cuda").eval()
    prompt = "The capital of France is"
    enc = tok(prompt, return_tensors="pt").to("cuda")

    import fla.ops.ark.packed_forgetting_attention.packed_causal as pc

    pc._packed_attention_device_profile = lambda device: "H100"

    def gen16():
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=16, do_sample=False)
        return {"text": tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True), "vram_bytes": int(torch.cuda.max_memory_allocated())}

    record("D_profile_h100_generate", gen16)
    torch.cuda.empty_cache()

    def gen16_no_validate():
        import fla.ops.ark.log_state_recurrence.chunk_fwd as cf

        cf._validate_prefill_support = lambda *a, **k: None
        cf._readout_sm_budget.cache_clear()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=16, do_sample=False)
        return {"text": tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)}

    record("E_profile_plus_validation_bypass", gen16_no_validate)
    torch.cuda.empty_cache()

    def decode_loop(prompt_text: str, prefill_tokens: int, gen_tokens: int):
        cache = StaticArkCache(model.config, batch_size=1, max_cache_len=8192, device="cuda", dtype=torch.bfloat16)
        hs = model.config.num_state_heads
        d = model.config.head_qk_dim
        v = model.config.head_v_dim
        for st in cache.states:
            st.initialize_recurrent_state(LogArkState(torch.zeros(1, hs, d, v, device="cuda", dtype=torch.float32), torch.full((1, hs, d), float("-inf"), device="cuda", dtype=torch.float32)))
            st._initialized = True
        ids = tok(prompt_text, return_tensors="pt")["input_ids"][0].tolist()[:prefill_tokens]
        generated = []
        step_times = []
        t_prefill = time.perf_counter()
        with torch.inference_mode():
            for pos, token_id in enumerate(ids):
                t1 = time.perf_counter()
                out = model(input_ids=torch.tensor([[token_id]], device="cuda"), past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t1)
                if pos == len(ids) - 1:
                    generated.append(int(torch.argmax(out.logits[0, -1]).item()))
            t_prefill_done = time.perf_counter()
            for _ in range(gen_tokens):
                t1 = time.perf_counter()
                out = model(input_ids=torch.tensor([[generated[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t1)
                generated.append(int(torch.argmax(out.logits[0, -1]).item()))
            t_end = time.perf_counter()
        decode_steps = step_times[len(ids):]
        return {
            "prompt_tokens": len(ids),
            "prefill_via_decode_s": round(t_prefill_done - t_prefill, 3),
            "decode_s": round(t_end - t_prefill_done, 3),
            "decode_tokens": len(generated),
            "decode_tok_s": round(len(generated) / max(t_end - t_prefill_done, 1e-9), 2),
            "step_median_s": round(statistics.median(step_times), 4) if step_times else None,
            "text": tok.decode(generated, skip_special_tokens=True)[:300],
            "vram_bytes": int(torch.cuda.max_memory_allocated()),
        }

    record("F_decode_loop_short_prompt", lambda: decode_loop(prompt, 6, 32))
    torch.cuda.empty_cache()

    def long_prompt():
        text = ("Write a function that sorts a list in Python. " * 60)
        return decode_loop(text, 256, 32)

    record("G_decode_loop_256tok_prompt", long_prompt)
    print(json.dumps(results, indent=2)[:5000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
