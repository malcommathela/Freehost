from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer

CKPT = "/content/ark-2b"
OUT = Path("/content/ark14/raw/ark-graph2.json")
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
    prompt_ids = tok("The capital of France is", return_tensors="pt")["input_ids"][0].tolist()

    def make_cache():
        cache = StaticArkCache(model.config, batch_size=1, max_cache_len=4096, device="cuda", dtype=torch.bfloat16)
        st0 = cache.states[0]
        hs = model.model.layers[0].attn.num_state_heads
        for st in cache.states:
            st.initialize_recurrent_state(LogArkState(torch.zeros(1, hs, st0._k.shape[-1], st0._v.shape[-1], device="cuda", dtype=torch.float32), torch.full((1, hs, st0._k.shape[-1]), float("-inf"), device="cuda", dtype=torch.float32)))
            st._initialized = True
        return cache

    def feed_prompt(cache):
        last = None
        with torch.inference_mode():
            for token_id in prompt_ids:
                out = model(input_ids=torch.tensor([[token_id]], device="cuda"), past_key_values=cache, use_cache=True)
            nxt = int(torch.argmax(out.logits[0, -1]).item())
            for _ in range(8):
                out = model(input_ids=torch.tensor([[nxt]], device="cuda"), past_key_values=cache, use_cache=True)
                nxt = int(torch.argmax(out.logits[0, -1]).item())
        return nxt

    def eager_continue():
        cache = make_cache()
        nxt = feed_prompt(cache)
        generated = []
        with torch.inference_mode():
            for _ in range(48):
                out = model(input_ids=torch.tensor([[nxt]], device="cuda"), past_key_values=cache, use_cache=True)
                nxt = int(torch.argmax(out.logits[0, -1]).item())
                generated.append(nxt)
        return generated

    def graph_continue():
        cache = make_cache()
        nxt = feed_prompt(cache)
        static_input = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
        static_logits = torch.zeros(1, 1, model.config.vocab_size, device="cuda", dtype=torch.bfloat16)

        def step():
            out = model(input_ids=static_input, past_key_values=cache, use_cache=True)
            static_logits.copy_(out.logits[:, -1:, :])

        with torch.inference_mode():
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                step()
            generated = []
            t0 = time.perf_counter()
            for _ in range(48):
                graph.replay()
                nxt2 = int(torch.argmax(static_logits[0, -1]).item())
                generated.append(nxt2)
                static_input.fill_(nxt2)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        return {"generated": generated, "tok_s": round(48 / elapsed, 2)}

    eager_tokens = record_eager = None

    def both():
        eager = eager_continue()
        graphed = graph_continue()
        return {
            "eager_tokens": eager,
            "graph_tokens": graphed["generated"],
            "graph_tok_s": graphed["tok_s"],
            "identical": eager == graphed["generated"],
            "eager_text": tok.decode(eager, skip_special_tokens=True),
            "graph_text": tok.decode(graphed["generated"], skip_special_tokens=True),
        }

    record("eager_vs_graph_continuation", both)
    print(json.dumps(results, indent=2)[:5000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
