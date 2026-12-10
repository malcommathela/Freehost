# Ark on free Colab: breakthrough attempt toward GLM-class inference at 100×

## TL;DR

- **Ark does not make GLM-5.3 runnable on free Colab.** Ark (`goombalab/ark @ 7b07cdf`) is a *different model architecture* (400M/2B hybrid attention/recurrent models trained from scratch), not an offloading runtime. It cannot load GLM weights — there is no weight-compatible path, and retrofitting GLM onto Ark's layer is a from-scratch retrain, not an inference trick.
- **Breakthrough found (narrower): Ark 2B runs on a Colab T4 at all**, despite requiring Hopper SM90 for its fast prefill. Via a decode-seeded token loop + CUDA graphs it generates **token-identical output at 42.6 tok/s** (eager loop: ~10–12 tok/s), with flat per-step latency from 256→1024 context (fixed recurrent state), 5.3 GB VRAM (bf16).
- **The "100×" framing resolves as follows:** vs Colibrì+GLM remote cold decode (~0.05–0.1 tok/s upstream NVMe; effectively 0 measured on Colab remote mount), 42 tok/s is ~400–800× — but it is a 2.3B base model, not GLM-5.3 (321B/744B). Against the comparable-size Transformers baseline on the same T4 (Qwen2.5-1.5B, 24–33 tok/s measured in issue #14), Ark-with-graphs is ~1.5×, and Ark quality for coding is *worse* (wrong Fibonacci implementation, base-model completions). There is no 100× at equal quality.
- **GLM-5.3/Flash on free Colab remains impossible by measured physics** across every approach below: the binding constraint is bytes-per-token × random-access latency vs a ~55 MiB/s remote (or ~0.64–3.2 GB/s local overlay, still ≫ container size/disk) delivery path, plus RAM (13 GB) below every upstream minimum (16–25 GB), plus disk (120.9 GB) below every container (194.7–429 GB) except IQ2-class quants that then don't fit RAM/VRAM working sets.

## What Ark is (from the repo + paper, arXiv:2612.06276)

Per layer and KV group, a learned router sends each token to exactly one of two memories: retained in a softmax KV cache, or compressed into a fixed-size recurrent state (`S = f·S + (1−r)·φ(k)vᵀ`, mean/log-mass form). Every query reads both under a shared normalizer with shared temporal decay. Training targets ~90% compression (pooled budget loss) with a softmax-teacher distillation loss for the router. Published results (2B, H100): ~90% less memory than a Transformer at 8K (25.3M vs 234.9M stored elements), 1.8× faster decode than a GLA hybrid and 3.8× faster than FlashAttention-4 at 64K context batch 8; commonsense average within ~1 pt of the best hybrid, perplexity 11.1 vs RoPE Transformer's 9.4.

Transferable principles for our scalability problem:

1. **Fixed-size state instead of growing cache** — decode step cost stops growing with context (verified live below: 256→1024 tokens, step median 82.6→83.1 ms).
2. **Learned per-entry placement** — the analog of expert pinning: spend exact memory only where retrieval needs it. Colibrì's usage-history pinning is the MoE-side version of the same idea; it cannot beat the bytes/token floor for cold experts.
3. **Eviction ≠ routing:** Ark beats training-free KV eviction at equal memory because placement is learned during training. Inference-time tricks on a frozen GLM (evict KV, drop experts) pay more quality per byte saved — quantified per approach below.

## Live T4 porting chain (five distinct blockers, in order)

Ark 2B checkpoint (`goombalab/ark-2b-1elu-8k @ a893ffe3…`, 9.1 GB) on Colab T4 (SM75, 15 GB VRAM, transformers downgraded to 4.55.4 per Ark's pin):

| # | Blocker | Evidence |
|---|---|---|
| 1 | Packed causal attention has device profiles only for GB300/B300 and H100 | `RuntimeError: packed causal attention fixed configs are only defined for GB300/B300 and H100; got TESLA T4` (`packed_causal.py:324`) |
| 2 | Log-state prefill hard-requires SM90, no fallback ("never select a different algorithm") | `RuntimeError: log-state matrix prefill requires an NVIDIA SM90 CUDA device` (`chunk_fwd.py:358`); ops README: "There is no serial implementation or fallback" |
| 3 | bf16 prefill kernels emit `.bf16x2` PTX, requires sm_80+ | ptxas fatal errors on SM75 (after bypassing #2's validator) |
| 4 | Packed-attention H100 tile configs exceed T4 shared memory | FP32: 229,376 B required vs 65,536 B limit; small tiles (16×32, stages 2→1) → 77,824 B, still over |
| 5 | Log-state readout kernel tile policy also Hopper-sized | FP32 generate with 16×16 packed tiles: next failure `adaptive_shared_readout_kernel` 131,072 B > 65,536 B (`chunk_o.py:764`) |

Each gate patched reveals the next; fully porting prefill to Turing is kernel surgery across at least three tile policies plus a bf16x2-free dot path, with correctness re-validation against their serial references. Not attempted further — see working path.

## Working path on T4: decode-seeded loop + CUDA graph

Initialize the recurrent state to zeros, mark the cache prefilled, and feed the prompt token-by-token through the decode path (which needs no SM90 prefill kernel), then capture one decode step in a CUDA graph:

| Measurement (bf16 unless noted) | Result |
|---|---|
| Load (from local disk cache) | ~36 s |
| Eager decode step (median, synced) | ~83–111 ms → **10–12 tok/s** |
| Eager prefill-via-decode, 256 tok | 23.5–31.1 s |
| Eager prefill-via-decode, 1024 tok | 91.5 s (step median flat: 83.1 ms — fixed-state scaling confirmed) |
| **CUDA-graph decode** | **42.6 tok/s, token-identical to eager** (48-token continuation, exact match) |
| VRAM peak | 5.35 GB (bf16), 10.4 GB (fp32) |
| Perplexity, quicksort snippet (101 tok) | 1.98 (predictable code; not a quality proof) |
| Coding completion ("compute Fibonacci") | **Wrong**: returns tuple logic, second attempt still incorrect — base-model quality ceiling |

Extrapolated serial-prefill cost: ~83 ms/token ⇒ 8K prompt ≈ 11 min, 32K ≈ 44 min (measured linear to 1024; labeled estimate beyond). Checkpoint `max_position_embeddings` is 8192, so long coding-agent prompts (system + tools + repo context) overflow the trained context regardless.

## Why GLM-5.3-class on free Colab fails: approach-by-approach

GLM-5.3-Flash reference facts (upstream docs + HF card): 321B total, ~18B active, 288 experts top-8, int4 container **194.7 GB**, resident ~12 GB at int4, **4.8 GB touched per token**, measured **44 s/token cold / 20 s/token warm** on an ordinary ~200 MB/s disk, floor 24 s/token on that disk. GLM-5.2/5.3 full: 744B, int4 container 419–429 GB, ~11 GB/token (issue #14 measurements: remote mount aggregate ceiling ~55 MiB/s → ~196 s/token floor; engine never initialized in 900 s).

| # | Approach | Verdict | Proof / bound |
|---|---|---|---|
| 1 | Colibrì + hf-mount remote lazy reads | **Impossible (measured)** | Issue #14: engine timeout at 900 s/600 s; 3.5 MiB/s single-stream cold expert reads; 9.5 GB fetched for headers alone; NFS listing OOM |
| 2 | Colibrì local int4 container on Colab disk | **Impossible (measured sizes)** | Flash int4 194.7 GB and GLM-5.2 int4 419 GB vs 120.9 GB disk; conversion peak = output + one shard (upstream) still exceeds disk for Flash and needs ~25 h of convert throughput upstream |
| 3 | GGUF IQ2_XXS (~95 GB) local + llama.cpp | **Not viable on this RAM/VRAM (bounded estimate)** | Fits disk barely (reserve violated in spirit: 95 GB of 120.9 GB). Upstream machine-D measurement (62 GB RAM, 24 GB GPU, dual NVMe): 5.2 tok/s. Colab has 13 GB RAM / 15 GB VRAM; working set streams from overlay disk (measured: 636 MB/s write, 3.2 GB/s sequential read direct, 1.9 GB/s buffered) ⇒ per-token 4.8 GB at int4-equivalent traffic ≫1 s/token even before latency; IQ2 cuts bytes ~2× vs int4 but quality at IQ2 is a different model class. Not measured end-to-end (95 GB download + session quota); labeled estimate |
| 4 | Expert pruning 50% (REAP/DERN/PuzzleMoE) | **Helps disk, not speed** | Halves container (~97 GB Flash) — fits disk. But top-8 routing still fetches 8 experts/token: bytes/token unchanged. Pruning pipeline needs calibration passes over the 321B model (RAM/time ≫ session). Quality: REAP reports near-lossless codegen at 50% on other models; unproven for GLM-5.3-Flash |
| 5 | Layer/block dropping | **Bounded, quality-risky** | Mixtral study: dropping 8 layers ≈ −1 pt MMLU; 4 blocks keep >90%. For Flash 42 sparse layers, dropping half the blocks halves bytes/token (~2.4 GB) — still ~40 s/token remote, ~2–5 s/token local-ideal, with unmeasured quality collapse risk on a frontier model whose value is its full depth |
| 6 | Extreme quantization (1.6–2.5 bit mixed) | **Quality wall** | Uniform 2-bit: −28 to −36% accuracy (Mixtral studies); best mixed-precision methods ~−3–4% at 2.5 bit with full calibration pipelines. Conversion on Colab: download+quantize 321B params within 13 GB RAM/2 cores — infeasible session-wise |
| 7 | Speculative decoding / MTP head | **≤~3×, not 100×** | Upstream GLM-5.2 MTP: 2.2–2.8 tokens/forward. Verify still touches all top-8 experts per layer; with remote fetches the verify pass dominates. Multiplies the floor by ≤3 |
| 8 | Top-p / top-k expert dropping at inference (`--topp 0.7`) | **~1.6× (measured upstream)** | 0.07→0.11 tok/s on NVMe dev box. Same physics, small constant |
| 9 | Ark (or any small model) as draft for GLM | **Invalid** | Vocab mismatch: Ark 32,000 vs GLM-5.3-Flash 154,880 — draft tokens mostly outside target vocab; acceptance ≈0 on anything but trivial text. Speed of sound: draft must share tokenizer |
| 10 | Multi-session expert-parallel Colab | **Blocked by platform** | Free tier: one GPU session (T4 allocations returned HTTP 503 repeatedly; L4 not entitled). Cross-VM expert fetch over internet adds the same ≥55 MiB/s-class latency per token plus quota/ToS exposure |
| 11 | Google Drive / external FUSE expert store | **Worse than hf-mount** | Same random-range physics with higher per-request latency (measured hf-mount cold 4 MiB ≈1 s); a slower store cannot beat a faster one's floor |
| 12 | Ark 2B as the served model (redefine the target) | **Works mechanically; fails the GLM-quality goal** | 42.6 tok/s graph decode on T4, flat step cost to 1024 ctx measured, 8K trained context cap, serial prefill ~83 ms/token, base-model coding quality poor (wrong Fibonacci). This is a 2.3B base model — not GLM-5.3-class capability |

## What the 100× would actually require (arithmetic, from measured constants)

For GLM-5.3-Flash at 4.8 GB/token: 5 tok/s (a minimal interactive bar, and exactly 100× its 0.05 tok/s-class cold streaming) needs sustained **24 GB/s** delivery of the *right* expert bytes — 400× the measured remote aggregate (55 MiB/s), ~8× the Colab overlay's best sequential read (3.2 GB/s), with random access in practice far below sequential. At 100 tok/s (100× the Transformers baseline): 480 GB/s — H100 HBM territory, for a model whose experts must also fit somewhere. No caching policy changes bytes/token; only residency (all experts in fast memory: ≥193 GB at int4 for Flash — 12× Colab disk, 15× Colab RAM) or a different (smaller/distilled) model changes the equation. Ark's lesson generalizes: per-token *working set* is the whole game, and it must be learned/baked into the architecture at training time — it cannot be retrofitted onto frozen GLM weights at inference.

## Recommendation

1. **Do not pursue GLM-5.3/Flash on free Colab further** — the approach matrix above closes every path with measured or upstream-measured bounds, not speculation.
2. **Ark 2B on T4 via decode-loop + CUDA graphs is a real, reproducible capability** (42.6 tok/s, flat scaling) if a small fast base model is ever useful (e.g. draft/completion sidecar). It is not a coding-agent model: 8K context, serial prefill, base-model quality. Integrating it into FreeHost's runtime would need a chat/instruction-tuned checkpoint that does not exist in the release.
3. If the goal is GLM-class quality at interactive speed, the honest options remain: (a) local NVMe + ≥32–64 GB RAM machine running Colibrì/llama.cpp streaming (upstream-measured 20–44 s/token Flash on ordinary disk, ~5 tok/s only with full residency on multi-GPU), or (b) hosted API (GLM-5.3-Flash is served from ~$0.02–0.05/1M tokens per provider listings) behind FreeHost's existing provider abstraction.

## Reproduce (from WSL2, Colab CLI authenticated)

```bash
colab new -s ark14 --gpu T4
# install: pip install "transformers>=4.53,<4.56" einops; git clone goombalab/ark @ 7b07cdf; pip install -e . --no-deps
# download: snapshot_download("goombalab/ark-2b-1elu-8k", revision="a893ffe351ad38d5b4475f15561f2dea9d86d5f2")
python3 experiments/ark-100x/test_ark_t4.py    # direct generate: SM90/Hopper gates
python3 experiments/ark-100x/test_ark_t4c.py bf16   # decode-seeded loop works (~10 tok/s)
python3 experiments/ark-100x/test_ark_graph2.py     # CUDA graph: 42.6 tok/s, token-identical to eager
```

Raw logs/JSON: `experiments/ark-100x/raw/`. Sessions used: `ark14` (T4, released and verified absent). No production FreeHost code changed.
