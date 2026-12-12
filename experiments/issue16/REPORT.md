# Issue #20 benchmark report — full T4 benchmark measured via CLI allocation (2026-12-12)

## Summary

Local implementation and automated tests for #17/#19/#18 are complete
(162 tests). On 2026-12-12 the Colab CLI backend allocated a T4
(`freehost-bench16`, Tesla T4, 15360 MiB) on the first attempt after 22
HTTP 503 rejections the previous day. The full harness benchmark ran:
1.5B fp16, 3B fp16, and 3B bnb-4bit, cold and warm, 3 coding trials +
arithmetic + tool-use per load (`results.json`), plus a through-the-API
quantized run via the real local server (`api-e2e-results.json`): OpenAI
coding, Anthropic arithmetic, OpenAI tool call, and streaming all pass on
bnb-4bit. Earlier evidence (browser T4 smoke, CPU cache probe) is retained
below and in sibling files.

## Live attempts

- 2026-12-11: 22 CLI T4 attempts → HTTP 503 (including after disconnecting
  the browser session). Web UI allocation worked (account holder ran
  `browser_smoke.py` in a browser T4; results in
  `browser-smoke-results.json`).
- 2026-12-12: CLI allocation succeeded immediately
  (`gpu-t4-s-ft-usw4a1-3qtuphs8buwtd`, Hardware: T4, Shape: Standard).
- Kernel-exec dropped during the bnb phases of the single-exec benchmark
  (bitsandbytes not installed on the fresh VM; the harness now installs
  it). fp16 phases had already checkpointed per phase. bnb phases were
  re-run over SSH with the same harness `run_child`, after wiping the bnb
  cache dir for a genuine cold download. All sessions stopped afterwards;
  final `colab sessions` → none active.

## Measured on T4 — full benchmark (`results.json`)

Versions: Python 3.13.18, torch 2.14.1+cu130, Transformers 5.24.1,
huggingface_hub 1.33.0, bitsandbytes 0.51.0 (CLI VM), CUDA 13.0, compute
capability 7.5. Fixed prompts, temperature 0; 3 coding trials + arithmetic
+ tool-use per load. Load time includes download on cold runs.

| Config | Phase | Download | Load (total) | Peak VRAM | Peak RSS | Disk high-water |
|---|---|---|---|---|---|---|
| qwen2.5-1.5b-fp16 | cold | 33.85 s | 52.72 s | 3,113,635,840 | 7,303,974,912 | 3,098,975,000 |
| qwen2.5-1.5b-fp16 | warm | 0 s (hit) | 10.68 s | 3,113,635,840 | 7,092,453,376 | 3,098,975,000 |
| qwen2.5-3b-fp16 | cold | 53.71 s | 82.87 s | 6,316,221,440 | 8,698,740,736 | 6,183,467,041 |
| qwen2.5-3b-fp16 | warm | 0 s (hit) | 31.09 s | 6,316,221,440 | 9,614,733,312 | 6,183,467,041 |
| qwen2.5-3b-bnb4 | cold | 222.23 s | 248.01 s | 2,140,733,440 | 6,596,042,752 | artifact 6,183,464,935 |
| qwen2.5-3b-bnb4 | warm | 0 s (hit) | 22.40 s | 2,140,733,440 | 6,414,057,472 | artifact 6,183,464,935 |

Generation quality (all configs, both phases): coding `def add` correct
3/3 trials, arithmetic `42` correct, tool-use emitted 1 correct
`get_weather` call. Decode throughput on these short outputs (12–17
tokens): 1.5B fp16 ~35 tok/s, 3B fp16 ~25 tok/s, 3B bnb-4bit ~13 tok/s —
indicative only at this sample size. TTFT after warmup ~50–120 ms across
configs (first trial per load includes one-off CUDA/init costs).

Peak-vs-predicted: measured VRAM peaks sit below profile minimums with
headroom (1.5B 3.11 GB < 3.4 GB min; 3B fp16 6.32 GB < 6.6 GB min; 3B
bnb4 2.14 GB < 2.4 GB min) — preflight predictions are conservative, as
intended. The 4B and Coder-3B profiles were not re-benchmarked in this
round; their catalogue values remain the 2026-12-09 measurements.

## Through-API quantized run (`api-e2e-results.json`)

Real local server (`freehost serve`, `FREEHOST_MODEL_ID=qwen2.5-3b-instruct-bnb4`)
against a fresh CLI-allocated T4 session: ready in 79.71 s including
6.18 GB download + 4-bit load. Checks: OpenAI coding correct
(TTFT 1242 ms, 12.0 tok/s over 12 tokens), Anthropic `/v1/messages`
arithmetic `42`, OpenAI tool call `get_weather{"city": "Paris"}` with
`finish_reason=tool_calls`, streaming produced multiple chunks. All HTTP
200. Session and server stopped afterwards; no orphaned sessions.

## Earlier evidence (retained)

- Browser T4 smoke (`browser-smoke-results.json`, 2026-12-11): fp16 cold
  load 139.45 s (download 101.64 s), peak VRAM 6,301,054,976 B; bnb-4bit
  warm load 35.91 s, peak VRAM 2,107,546,624 B; both generations correct.
  Consistent with the CLI benchmark within run-to-run variance.
- CPU cache probe (`cpu-probe-results.json`, 2026-12-11): interrupted
  download resumed/completed and verified, warm reuse 0.005 s, prune
  protected the active model, CPU generation correct.
- Bug found by probing and fixed: huggingface_hub 1.33 Xet CAS layout
  made size accounting report 13 MB for a 3 GB model; fixed with
  inode-deduplicated chain-following accounting + unreferenced-CAS
  cleanup on prune (post-fix CPU probe: 3,312,161,201 B).

## Consequences for the catalogue

- `qwen2.5-3b-instruct-bnb4` is supported by ID (not a consumer/setup
  default): T4-validated load/generation/tool-use/API with ≥3 trials.
  Trade-off to document for users: ~3× less VRAM, ~half the decode
  throughput of fp16 on short outputs, same 6.18 GB disk artifact.
- Runtime quantization does not shrink disk usage. Low-storage users
  still benefit from the bounded cache, preflight, and pruning (#17/#19).
