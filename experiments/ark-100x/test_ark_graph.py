from __future__ import annotations

import json
import math
import statistics
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer

CKPT = "/content/ark-2b"
OUT = Path("/content/ark14/raw/ark-graph.json")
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

    def make_cache():
        cache = StaticArkCache(model.config, batch_size=1, max_cache_len=16384, device="cuda", dtype=torch.bfloat16)
        st0 = cache.states[0]
        d = st0._k.shape[-1]
        v = st0._v.shape[-1]
        hs = model.model.layers[0].attn.num_state_heads
        for st in cache.states:
            st.initialize_recurrent_state(LogArkState(torch.zeros(1, hs, d, v, device="cuda", dtype=torch.float32), torch.full((1, hs, d), float("-inf"), device="cuda", dtype=torch.float32)))
            st._initialized = True
        return cache

    def eager_bench(prompt_text: str, prompt_tokens: int, gen_tokens: int):
        cache = make_cache()
        ids = tok(prompt_text, return_tensors="pt")["input_ids"][0].tolist()[:prompt_tokens]
        generated = []
        step_times = []
        with torch.inference_mode():
            t0 = time.perf_counter()
            for pos, token_id in enumerate(ids):
                t1 = time.perf_counter()
                out = model(input_ids=torch.tensor([[token_id]], device="cuda"), past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t1)
                if pos == len(ids) - 1:
                    generated.append(int(torch.argmax(out.logits[0, -1]).item()))
            t_prefill = time.perf_counter() - t0
            t1 = time.perf_counter()
            for _ in range(gen_tokens):
                out = model(input_ids=torch.tensor([[generated[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
                generated.append(int(torch.argmax(out.logits[0, -1]).item()))
            torch.cuda.synchronize()
            t_decode = time.perf_counter() - t1
        return {"mode": "eager", "prompt_tokens": len(ids), "prefill_via_decode_s": round(t_prefill, 3), "decode_tok_s": round(len(generated) / max(t_decode, 1e-9), 2), "step_median_s": round(statistics.median(step_times), 4), "text": tok.decode(generated, skip_special_tokens=True)[:200]}

    def graph_bench():
        cache = make_cache()
        prompt_ids = tok("The capital of France is", return_tensors="pt")["input_ids"][0].tolist()
        static_input = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        static_logits = torch.zeros(1, 1, model.config.vocab_size, device="cuda", dtype=torch.bfloat16)

        def step_with(token_tensor):
            out = model(input_ids=token_tensor, past_key_values=cache, use_cache=True)
            static_logits.copy_(out.logits[:, -1:, :])
            return out

        with torch.inference_mode():
            for token_id in prompt_ids:
                static_input.fill_(token_id)
                step_with(static_input)
            torch.cuda.synchronize()
            for _ in range(5):
                step_with(static_input)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                step_with(static_input)
            generated = []
            t1 = time.perf_counter()
            for _ in range(64):
                graph.replay()
                generated.append(int(torch.argmax(static_logits[0, -1]).item()))
                static_input.fill_(generated[-1])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t1
        return {"mode": "cuda_graph", "decode_tok_s": round(64 / elapsed, 2), "text": tok.decode(generated, skip_special_tokens=True)[:200], "note": "warmup steps consumed before capture; generated continuation only"}

    record("eager_256", lambda: eager_bench("Write a function that sorts a list in Python. " * 60, 256, 64))
    record("eager_1024", lambda: eager_bench("Write a function that sorts a list in Python. " * 240, 1024, 64))
    record("cuda_graph_decode", graph_bench)

    def ppl_probe():
        text = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n"
        ids = tok(text, return_tensors="pt")["input_ids"][0].tolist()
        cache = make_cache()
        total_nll = 0.0
        count = 0
        with torch.inference_mode():
            for pos, token_id in enumerate(ids[:-1]):
                out = model(input_ids=torch.tensor([[token_id]], device="cuda"), past_key_values=cache, use_cache=True)
                logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
                total_nll += float(-logp[ids[pos + 1]].item())
                count += 1
        return {"tokens_scored": count, "perplexity": round(math.exp(total_nll / max(count, 1)), 3)}

    record("perplexity_quicksort_snippet", ppl_probe)

    def coding_probe():
        cache = make_cache()
        prompt_ids = tok("Write a Python function to compute Fibonacci numbers:\n", return_tensors="pt")["input_ids"][0].tolist()
        generated = []
        with torch.inference_mode():
            for pos, token_id in enumerate(prompt_ids):
                out = model(input_ids=torch.tensor([[token_id]], device="cuda"), past_key_values=cache, use_cache=True)
                if pos == len(prompt_ids) - 1:
                    generated.append(int(torch.argmax(out.logits[0, -1]).item()))
            for _ in range(80):
                out = model(input_ids=torch.tensor([[generated[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
                generated.append(int(torch.argmax(out.logits[0, -1]).item()))
        return {"text": tok.decode(generated, skip_special_tokens=True)}

    record("coding_completion", coding_probe)
    print(json.dumps(results, indent=2)[:6000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
