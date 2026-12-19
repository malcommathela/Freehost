# Inference Performance 2.0 — Colibrì research, benchmarks, and implementation

Issue: #33. Branch: `feat/inference-performance-2`. PR #32 (Reliability 2.0) untouched.
Base: `main` at `4e76c88` (FreeHost v0.2.1).

## 1. Existing runtime audit (main)

FreeHost has two processes. The local control plane (`src/freehost/`) allocates a
Colab session, uploads `src/freehost/remote_agent.py`, forwards a port over SSH,
and proxies OpenAI/Anthropic requests. The remote agent is a standalone FastAPI
app (no local package imports) that loads one Hugging Face model with
Transformers (`AutoModelForCausalLM`), optionally bitsandbytes-quantized
(`FREEHOST_QUANTIZATION=fp16|bnb-4bit|bnb-8bit`), and serves
`/v1/chat/completions` (streaming and non-streaming) plus `/v1/messages` via the
local proxy.

Generation path on `main` (before this branch):

- One `threading.Thread` per request calling `_MODEL.generate(...)` with a
  `TextIteratorStreamer`; no lock serializing access to the shared model.
- Full prompt is tokenized and prefilled on every request. No KV-prefix reuse,
  even though coding harnesses resend the same system prompt and a growing
  conversation every turn.
- No speculative/prompt-lookup decoding; plain autoregressive decode.
- FP16 load: `from_pretrained(dtype=..., low_cpu_mem_usage=True)` loads weights
  on CPU, then `model.to(device)` copies them to the GPU (a second full-model
  copy and extra peak RAM). No explicit `attn_implementation`, so the library
  default applies.
- Every load, warm or cold, calls `HfApi.model_info` to resolve the revision
  (a network round trip) even when profiles pin an immutable revision and the
  snapshot is already cached locally.
- `temperature`/`top_p` are passed to `generate` with `do_sample = temperature > 0`;
  a custom `StoppingCriteria` implements cancellation and text-stop halting;
  `StreamFilter` post-processes streamed text for stop sequences and tool calls.
- Stats already emitted per generation (`ttft_ms`, `decode_tokens_per_s`,
  `prompt_tokens`, `completion_tokens`) in the `freehost` response field —
  reused, and extended additively, by this branch.

Historical T4 baselines (2026-12-12, `experiments/issue16/REPORT.md`, retained
as reference, not used as current numbers):

| Configuration | Cold load | Warm load | Peak VRAM |
|---|---:|---:|---:|
| Qwen2.5-1.5B FP16 | 52.72 s | 10.68 s | 3.11 GB |
| Qwen2.5-3B FP16 | 82.87 s | 31.09 s | 6.32 GB |
| Qwen2.5-3B BNB-4bit | 248.01 s | 22.40 s | 2.14 GB |

Local test baseline on this branch's base (`main`): 207 passed, 4 skipped,
1 pre-existing failure (`test_check_resource_env_rejects_insufficient_ram_and_vram`
fails on Windows because `os.sysconf` is unavailable; it passes on Linux).

## 2. Colibrì investigation

Upstream: `JustVugg/colibri`, checked 2026-12-19. Latest release v2.4.0
(2026-12-06). Pure C engine, one file per model family, CPU/Vulkan/CUDA/Metal
backends, Apache-2.0. Its stated purpose is running frontier **MoE** models
(GLM-5.2 744B, DeepSeek V4, Qwen3.6/3.8 MoE, Kimi K3, MiMo, Mistral-Large-4,
OLMoE) by placing experts across VRAM/RAM/NVMe and streaming cold experts from
disk. No engine exists for dense Qwen2.5-1.5B/3B, Qwen2.5-Coder-3B, or
Qwen3-4B-Instruct-2507 — FreeHost's entire supported catalogue. The smallest
chat models in Colibrì's catalogue are 26B-class MoE/hybrids with 8–23 GB
downloads, versus FreeHost's 3–8 GB dense artifacts and a 15 GB T4. Adopting
Colibrì as a backend would mean changing the model catalogue, not just the
engine, and would re-introduce exactly the remote/disk expert paging that the
earlier FreeHost experiment (#14, `exp/issue14-colibri`) measured as a loss due
to metadata discovery and network I/O overhead. That approach was not repeated.

Technique-by-technique verdicts (sources: upstream `docs/speculative.md`,
`docs/api.md`, README model tables and benchmark tables):

| # | Technique | Applies to FreeHost? | T4? | Verdict |
|---|---|---|---|---|
| 1 | Native MTP speculative decoding | No MTP head exists in Qwen2.5-1.5B/3B or Qwen3-4B-2507 checkpoints; Colibrì's heads belong to Qwen3.6/3.8, GLM-5.2, DeepSeek V4.1 checkpoints that Colibrì converts. HF draft-model (`assistant_model`) needs a compatible draft checkpoint and extra VRAM on a 15 GB card already holding a 6.3 GB FP16 model. | n/a | **Rejected** — no compatible head/draft for supported profiles; would require new models and unproven draft quality on T4. |
| 2 | Prompt-lookup speculation | Yes. Lossless n-gram drafting from the prompt/history itself; works with stock Transformers `generate(prompt_lookup_num_tokens=...)` on dense Qwen2.5. Colibrì measures +6–7% on code edits, ~0% (gated off) on free chat, byte-identical output. | Yes, pure generate-time feature | **Implemented** — `FREEHOST_PROMPT_LOOKUP_TOKENS` (default 5). |
| 3 | CPU/GPU execution overlap | Colibrì overlaps expert disk reads with compute. FreeHost's profile fits entirely in VRAM; there is no per-token disk read to overlap. HF generate already keeps the decode loop on-device between Python steps. | n/a | **Not applicable** to resident dense models. |
| 4 | GPU-resident execution / sync reduction | Partially. Colibrì's CUDA chain is a bespoke kernel stack for its MoE engines. For HF, the transferable part is: explicit SDPA attention (no eager fallback), direct-to-device weight load (no CPU staging copy), and serialized generation (no thread races on one model). | Yes (SDPA is the right backend for sm75; FlashAttention-2 requires sm80+) | **Implemented** the HF-level equivalents; bespoke CUDA chains rejected (no compatible engine). |
| 5 | KV-cache reuse / prefix caching | Yes — highest-value transferable idea. Colibrì parks/resumes conversation KV (`COLI_PARK`: 86 s → 4.9 s on a 14,810-token second turn in their measurement) and reuses prompt prefixes. Coding harnesses resend identical prefixes every turn. | Yes | **Implemented** — single-entry exact-token-prefix KV cache in the remote agent (see §4). |
| 6 | Memory allocation & quantisation | Already present (bitsandbytes profiles, bounded HF cache). Colibrì's int4 containers/ANS expert compression target disk-streamed MoE experts; not applicable to resident dense weights. | n/a | **No change** — existing profiles kept. Note BNB-4bit remains ~2× slower decode than FP16 on T4 (issue16 measurements); no evidence to change defaults. |
| 7 | Efficient attention & prefill | SDPA explicit (above). Chunked prefill / paged attention are serving-stack features (vLLM-style) not available in the current HF `generate` path without replacing the backend. Prefix reuse (5) attacks the same prefill cost for repeated prefixes. | SDPA yes | **Implemented** SDPA + prefix reuse; paged continuous batching rejected as backend replacement without evidence (see 8). |
| 8 | Batching / concurrent scheduling | Colibrì `serve --kv-slots` decodes multiple conversations together. HF `generate` has no cross-request batching in this code path; naive concurrent threads race on one model (current `main` behaviour). Transformers ≥5 ships continuous batching, but adopting it rewires streaming/cancellation/tool parsing around a new manager — a backend replacement, contrary to evidence-first scope. | Contention is real on T4 | **Partially implemented** — FIFO generation lock (correctness + predictable scheduling). Continuous batching recorded as future work requiring its own T4 A/B. |
| 9 | Model loading & warm-start | Colibrì irrelevant. Measured local waste: CPU-staged FP16 load and a metadata API call on every warm start despite pinned revisions. | Yes | **Implemented** — `device_map={"": device}` direct load; pinned+verified snapshot skips `model_info`. |

Colibrì as an optional backend was therefore **not** adopted: zero supported
models overlap with FreeHost's catalogue, and its core mechanism (expert
paging) is the previously measured failure mode. Its prompt-lookup and
prefix-reuse ideas were adopted through stock Transformers instead.

## 3. Benchmark methodology

Harness: `experiments/inference-perf2/run_t4_bench.py` (VM-side driver) —
executes on the Colab VM via `colab exec`, fetches `remote_agent.py` twice
(baseline from `main`, optimized from this branch), and for each variant runs
two fresh child processes (cold = wiped HF cache dir, warm = same cache dir)
against the identical pinned model `Qwen/Qwen2.5-3B-Instruct@aa8e7253`,
FP16, temperature 0 (determinism check via output SHA), measuring:

- model load time (`model_load_s`, `download_s`, `cache_hit`, artifact source)
- per-generation TTFT, decode tok/s, prompt/completion tokens, elapsed
- long-prefix (12,000-char system prompt) first vs exact-repeat vs followup
- repeat-code prompt (prompt-lookup favouring workload)
- tool-call correctness, sampled-temperature completion
- 4-way concurrent generation wall time and per-request correctness
- peak VRAM (`torch.cuda.max_memory_allocated`) and peak RSS

`experiments/inference-perf2/bench.py` is the HTTP-level equivalent for use
against a tunnelled `freehost serve` (same scenarios through the real API).

## 4. Optimisations implemented

All in `src/freehost/remote_agent.py`; APIs, streaming, cancellation, tool
parsing and lifecycle behaviour unchanged. New stats fields are additive
(`cached_prompt_tokens`, `prompt_lookup_tokens`).

1. **Prompt-lookup decoding** (`perf(runtime)`): `prompt_lookup_num_tokens=5`
   by default (`FREEHOST_PROMPT_LOOKUP_TOKENS=0` disables). Drafts are verified
   by the target model inside `generate`, so greedy output is identical;
   sampled decoding remains lossless assisted generation. Disabled on
   prefix-cache hits, where HF's candidate generator only sees the suffix
   token ids (correctness over marginal speed).
2. **SDPA attention**: `attn_implementation="sdpa"` on all load paths, with a
   `TypeError` fallback for older Transformers. (FlashAttention genuinely does
   not support T4's sm75.)
3. **Direct-to-device FP16 load**: `device_map={"": device}` +
   `low_cpu_mem_usage` — weights no longer staged through CPU then copied.
4. **Warm-start metadata skip**: when the revision is pinned and the local
   snapshot verifies, `load_model` skips the `HfApi.model_info` round trip
   (`artifact_bytes_source="pinned-cache"`); any doubt falls back to metadata.
5. **Generation lock**: `_run_generation` calls are serialized FIFO. Previously
   concurrent requests raced `generate` on one shared model from multiple
   threads. This is a correctness/scheduling fix; the lock also makes prefix
   cache store/reuse race-free.
6. **Prefix KV reuse** (`perf(cache)`): after each generation the agent keeps
   one entry — the exact prompt token ids plus a GPU clone of the KV cache
   cropped to the prompt length (bounded: ≥128 and ≤8192 tokens,
   `FREEHOST_PREFIX_CACHE*` knobs). The next request computes the exact common
   token prefix; if ≥128 tokens match, generation receives the full prompt
   ids plus `past_key_values=<cloned, cropped cache>` (the library slices
   internally to the uncached suffix — see §8.3 for why suffix-only feeding
   was removed), so prefill cost for the shared prefix is skipped. Isolation
   is by exact token equality: different conversations share nothing unless
   their rendered prompts genuinely share a token prefix (the common system
   prompt), and the cache is cloned before reuse so generation never mutates
   the stored entry. Cropping uses `DynamicCache.crop` with per-version
   semantics detection (target-length on 4.x, tokens-to-remove on 5.x),
   with layer-slicing and legacy-tuple fallbacks. Enforced floor:
   transformers ≥4.45 (checked at load); validated on 4.57.6 and 5.x (§8.3).

Rejected: MTP/draft-model speculation (no compatible head/checkpoint),
Colibrì backend (no overlapping models; expert paging previously measured as
a loss), continuous batching (backend rewrite; needs its own A/B), `torch.compile`
(cold-compile cost on an ephemeral Colab VM eats the win for short sessions),
CUDA graphs (same), remote weight paging (explicitly excluded by the brief).

## 5. T4 results (measured 2026-12-19, real hardware)

Hardware: Google Colab Tesla T4 (15,360 MiB shown as 14,912 MiB usable),
session `freehost-perf2` allocated via `google-colab-cli` in WSL Ubuntu and
stopped after the run. Python 3.13.18, torch 2.14.1+cu130, Transformers
5.24.1, huggingface_hub 1.33.0, CUDA 13.0, compute capability 7.5.
Model: `Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1`,
FP16, temperature 0, identical pinned prompts for both variants; baseline =
`main` agent, optimized = this branch's agent fetched from the branch tip.
Full machine-readable data: `t4-results.json` (from `run_t4_bench.py`).
Single run per cell (n=1); short-output decode rates are indicative only.

### Load and memory

| Metric | Baseline | Optimized | Delta |
|---|---:|---:|---:|
| Cold load (incl. 6.18 GB download) | 260.21 s (download 221.53 s) | 251.70 s (download 227.27 s) | −3.3% total; non-download load 38.68 s → 24.43 s (−36.8%) |
| Warm load (cache hit) | 34.71 s | 12.63 s | **−63.6%** |
| Peak VRAM | 6.59 GB | 6.46 GB | −2.0% |
| Peak RSS (warm) | 10.05 GB | 7.25 GB | **−27.9%** (no CPU staging copy) |
| Peak RSS (cold) | 9.88 GB | 6.43 GB | −34.9% |

Warm-load win decomposes into the pinned-cache metadata skip
(`artifact_bytes_source="pinned-cache"`, `download_s=0.0`) and direct-to-GPU
`from_pretrained` (no CPU copy then `.to(device)`).

### Generation (warm phase)

| Scenario | Baseline | Optimized | Delta |
|---|---:|---:|---:|
| Long prefix (2,319 tok) first TTFT | 668 ms | 695 ms | ~equal (first prefill) |
| Long prefix exact-repeat TTFT | 671 ms | **60 ms** | **−91%** (2,318 tok served from prefix KV cache) |
| Long-prefix decode (prompt lookup on) | 24.0 tok/s | 46.2 tok/s | +92% (output echoes prompt phrasing; workload-specific) |
| Repeat-code decode | 24.3 tok/s | 33.6 tok/s | +38% (prompt lookup) |
| Short coding decode (12 tok; noisy) | 23.8 tok/s | 30.4 tok/s | +28% indicative |
| 4 concurrent short gens, wall | 2.71 s | 1.59 s | −41% (serialized lock vs thread thrash) |

Correctness: greedy output SHA-256 prefixes are **identical between baseline
and optimized for every scenario in both phases** (coding, long-prefix,
repeat-code, tool-use, sampled-arithmetic). Tool call still emitted
(`get_weather`, 1 call). Sampled generation completes normally with prompt
lookup enabled. No output-quality trade-off was measured.

### Bugs found by the T4 run (fixed before these numbers)

1. Transformers 5.x `DynamicCache.crop()` takes `tokens_to_remove`
   (negative), not a positive target length — first optimized run failed on
   the long-prefix repeat. Fixed by detecting the `crop` signature.
2. Manually slicing cache layer tensors desyncs 5.x cache metadata
   (`cannot reshape tensor of 0 elements ... [1, 0, -1, 128]`). Fixed by
   using `crop()` itself on a deep copy.
3. Transformers 5.x `generate(past_key_values=...)` expects the **full**
   `input_ids` (it slices internally); suffix-only ids fail with the same
   reshape error. Fixed with `cache_feed_tokens`: ≥5 → full ids, ≤4 → suffix
   ids (the documented ≤4 pattern). Verified on the VM that full-ids+cache
   output is token-identical to no-cache generation.

These were caught only because the benchmark executed the prefix-cache path
on real hardware with the real library version — the unit tests use fakes
and cannot catch API-semantics changes. Residual risk: the ≤4 suffix path is
covered by unit tests of the selection logic but was not re-run on T4 (the
remote environment installs latest `<6`, i.e. 5.x).

## 6. Limitations and risks

- Prefix cache is single-entry (last prompt). Multi-conversation workloads
  still benefit whenever turns arrive consecutively per conversation, and the
  common harness case (one active coding session) is the target. A bounded
  multi-entry/radix cache is future work.
- Prompt lookup gives ~0% on free-form chat by design (drafts rarely match);
  gains concentrate on code/repetitive output, matching Colibrì's measurements.
- All speedups above are generation-path only; cold download time (network)
  is unchanged and dominates first-ever cold start.
- n=1 per cell on T4; run-to-run variance (especially download and short
  decode rates) exceeds some deltas. The load, RSS, TTFT-repeat, and
  hash-equality results are large relative to that variance.
- Superseded by §8: repeated measurements replaced the n=1 figures above,
  and the ≤4 feeding path was re-validated on real 4.x (full-ids feeding;
  suffix path deleted). Remote installs pin `transformers>=4.45,<6`.

## 8. Validation addendum — repeated benchmarks, compatibility, hardening (2026-12-19)

Section 5 above is the preliminary single-run measurement. This addendum
supersedes it where they differ. Machine-readable data:
`results2.json` (20 T4 runs), `summary2.json` (statistics),
`cpu-validation-4.57.6.json`, `cpu-validation-5.27.1.json`.

### 8.1 Repeated T4 benchmarks (n=5 loads per cell, alternating order)

Sessions `freehost-perf2-r2` (died mid-campaign; detailed data was VM-local
and lost — only load lines survived in the local log) then
`freehost-perf2-r3` (complete; per-rep JSON streamed to the local log).
Method: `run_t4_bench2.py`; fresh child process per rep; 1 warmup generation
excluded; 5 generation reps per scenario inside each warm child (n=25 per
scenario); variant order alternated per rep. Warm rep0 in each variant
downloaded into a fresh cache during its load, so warm-load statistics are
reported both including rep0 (n=5) and excluding it (n=4).

Loads (seconds; median / mean / stdev / range):

| Cell | Baseline | Optimized |
|---|---|---|
| warm (n=5) | 35.6 / 57.1 / 49.3 / 33.5–145.3 | 23.7 / 34.9 / 35.8 / 13.3–98.3 |
| warm excl. rep0 (n=4) | 34.7 / 35.1 / 1.8 / 33.5–37.5 | 19.5 / 19.1 / 5.3 / 13.3–23.9 |
| cold total (n=5) | 96.3 / 126.2 / 61.6 / 79.4–231.9 | 134.2 / 179.2 / 90.5 / 96.9–299.9 |
| cold non-download (n=5) | 32.9 median | 29.2 median |

Warm load improves −43.8% (excl.-rep0 medians) / −33.3% (incl. rep0). Cold
totals are dominated by download-network variance (optimized draws happened
to be slower); the non-download portion improves −11.4%. The preliminary
−63.6% single-run warm figure did not hold up — reported here honestly.

Memory (medians): peak RSS warm 8.41 GB → 7.26 GB (−13.7%), cold
8.83 GB → 6.24 GB (−29.3%). Peak VRAM is constant across reps (stdev 0):
warm 6.59 GB → 6.46 GB, cold 6.30 GB → 6.19 GB. No growth trend across the
25+ generations per child.

Generation (warm, n=25 per scenario, medians): long-prefix repeat TTFT
720.5 ms → 45.1 ms (−93.7%, 2,318 cached tokens); long-first decode
23.3 → 45.3 tok/s (+94%, prompt-echoing workload); repeat-code decode
23.4 → 40.2 tok/s (+72%); coding decode +37% (12-token outputs, noisy);
tool-use decode +41%. Greedy output hashes identical baseline-vs-optimized
for every scenario, phase, and rep. Concurrent 4×short wall: 2.73 s → 1.60 s
medians (−41.6%, no errors) — the optimized path serializes generation by
design and is still faster than baseline thread thrashing.

### 8.2 Prompt-lookup ablation and default

Repeat-code decode (optimized, n=10 per value): lookup 0 → 23.7 tok/s,
3 → 34.6, **5 → 40.9**, 8 → 42.2. Default 5 retained: 8 adds only +3.3% over
5 on the most favourable workload while wasting more verify compute when
drafts miss; 5 captures nearly all of the gain. Prefix ablation TTFT
(long repeat): off 752 ms vs on 45 ms.

### 8.3 Transformers compatibility matrix

Validated with a real model (`Qwen/Qwen2.5-0.5B-Instruct`, CPU):
Transformers **4.45.2**, **4.57.6** and **5.27.1** (torch 2.16.0+cpu) pass
the full `validate_cpu.py` suite (both ends of the 4.x range, including the
legacy-tuple cache format returned before 4.47); **5.24.1** additionally
validated on T4 (3B). The enforced floor ≥4.45 (`validate_transformers_version`
at load, clear error below it) is therefore evidence-backed, with the remote
installer pinned `transformers>=4.45,<6`. Final audit also fixed the load
fallback for 4.45: a `TypeError` retry now drops `attn_implementation` and
renames `dtype`→`torch_dtype` together (4.45 rejects `dtype=`, and the
previous either/or retry could resubmit it).

Critical fix found by 4.x validation: the original ≤4 suffix-only feed
throws `IndexError` inside `generate` on 4.57.6. Full-`input_ids` +
`past_key_values` feeding (internally sliced) works identically on 4.57.6
and 5.x, so the agent now uses full-ids feeding unconditionally and the
suffix path was deleted rather than patched around.

### 8.4 CPU validation (correctness gate, not speed)

`validate_cpu.py`, real Qwen2.5-0.5B-Instruct on CPU (Windows host):
all 21 checks pass on both versions — prompt-lookup greedy equality
(0/3/5/8), prefix-hit equality (514 cached tokens), prefix-mismatch
invalidation, same-prefix/different-conversation isolation (489 cached,
output equal to its own baseline), multi-turn followup equality,
cancellation mid-generation + next request unaffected, two concurrent
requests equal to sequential baselines, tool-call structure equality with
lookup on/off, stop-sequence handling, sampled completion, cache bounded.

### 8.5 Hardening from validation

- Cross-platform RAM measurement (`total_ram_bytes`): Unix `sysconf`,
  Windows `GlobalMemoryStatusEx`. This fixes the pre-existing Windows-only
  test failure at its root (RAM was unmeasurable on Windows, so the
  `MIN_RAM=1` phase failed); the test is unchanged and now passes on
  Windows, Linux CI (3.10/3.12) green. Not worsened by this PR — it failed
  identically on unmodified `main` in this environment.
- `FairGenerationLock`: FIFO ticket lock replacing `threading.Lock`;
  a request cancelled while waiting aborts with an error event instead of
  generating. Unit-tested for FIFO order and cancel-while-waiting.
- Prefix-cache length guard: a cache whose actual sequence length does not
  match the stored token ids (e.g. generation halted mid-prefill) is never
  stored or reused. This closes the partial-cache-after-cancellation hole.
- Final pre-merge audit additions: the cache is stored only when the
  generation worker has actually finished (`worker.is_alive()` guard — a
  timed-out join can no longer publish a late cache), and the single-entry
  prefix cache is cleared whenever a model is (re)loaded, binding cached
  state to model identity explicitly on top of the process-lifetime
  single-model design. Store index audit: holder errors raise before the
  store call; `outputs=None` stores nothing; interrupted generations are
  never replayed (no retry path exists in the agent, and this PR does not
  touch the local control plane where PR #32's recovery lives).

Known limitation: there is still no model-unload/shutdown API, so "shutdown
during pending work" reduces to process exit; queued requests then die with
the process. Generation is deliberately serialized — no concurrent GPU
generation is claimed.

## 7. Commits

- `b57a532` test(perf): add reproducible inference benchmark harness
- `e5f6f31` perf(runtime): prompt-lookup decoding, SDPA direct-to-GPU load, generation lock (includes prefix KV cache)
- `cb431e1` test(e2e): cover prefix cache, prompt lookup and load kwargs
- `e4e14d5` fix(runtime): slice KV cache layers instead of crop() for prefix reuse
- `19d424f` fix(runtime): handle Transformers 5.x cache crop semantics
- `5036a61` fix(runtime): feed full ids with past cache on Transformers 5.x
- `fd015ca` docs(perf): report measured T4 results for inference performance 2.0
- `1291b76` fix(runtime): cross-platform RAM check, fair generation lock, prefix cache length guard
- `654a067` test(perf): repeated-measurement T4 driver and real-model CPU validation
- `4a3528a` test(perf): free cold benchmark cache between repetitions
- `5f31c8f` test(perf): add repeated T4 benchmark validation (5 reps, alternating order)
- `383f002` fix(runtime): use full-ids past-cache feeding on all Transformers versions, enforce >=4.45
- final commit: validation addendum + CPU validation artifacts

Tests: 218 passed, 4 skipped, 0 failed (the former Windows-only failure is
fixed, see §8.5). New tests extend `tests/test_remote_agent.py` (prefix
cache store/lookup/isolation, crop semantics for both API generations,
legacy tuple crop, load kwargs, generate-options gating, fair-lock FIFO
and cancel-while-waiting, cache length guard, transformers version floor).

Cleanup: Colab sessions `freehost-perf2` (first campaign) and
`freehost-perf2-r3` (repeated campaign; `freehost-perf2-r2` died mid-run
server-side) were stopped or expired; verified no active sessions remain.
No tunnels or VM processes left running by this work.
