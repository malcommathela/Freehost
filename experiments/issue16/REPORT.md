# Issue #20 benchmark report — status: BLOCKED on live Colab T4 allocation

## Summary

Local implementation and automated tests for #17/#19/#18 are complete. The
real-hardware acceptance gates (#18 quantized validation on a real GPU,
#20 cold/warm/disk/TTFT/tokens-per-sec measurements on a T4, and the
through-the-API quantized run) are **blocked**: Colab authenticated
successfully, but every T4 allocation attempt was rejected by the backend
with HTTP 503 ("capacity for this runtime may be temporarily unavailable").
No measurements below are fabricated, and no session was ever allocated, so
there are no orphaned sessions or processes to clean up.

## Live attempts (2026-12-11, WSL Ubuntu)

- `colab` CLI 0.8.1, `colab sessions` → authenticated, no active sessions.
- 8 T4 allocation attempts for session `freehost-bench16` (3 with the
  prior retry helper, then in-script retries): all HTTP 503 while
  allocating T4.
- L4 probe rejected: account not entitled to L4 ("You may not have quota
  or entitlement for this accelerator").
- Final check: `colab sessions` → "No active sessions found on server."

## What was ready to run

`run_benchmark.py` (local, WSL) provisions a dedicated `freehost-bench16`
T4 session, uploads `src/freehost/remote_agent.py` and
`benchmark_remote.py`, and executes it. On the VM it:

1. Interrupts a real 1.5B snapshot download after 4 s and records the
   incomplete-blob count (recovery probe).
2. For each config — `qwen2.5-1.5b-fp16`, `qwen2.5-3b-fp16`,
   `qwen2.5-3b-bnb4` (all at pinned immutable revisions) — runs a cold
   child (empty-cache download + verified load via the production
   `remote_agent.load_model`) and a warm child (cache reuse), recording
   load/download time, cache hit, cache/disk high-water, peak RSS,
   versions, GPU/compute capability, and peak VRAM.
3. Per load, runs fixed deterministic prompts (temperature 0): the coding
   prompt three times (`def add` check), an arithmetic check (`42`), and a
   `get_weather` tool-use check through the production generation path,
   recording TTFT, decode tokens/s, and completion tokens from the
   `freehost` stats block.

On success it writes `results.json` beside this report and always stops
the bench session. Re-run when T4 capacity returns:

```bash
~/.venvs/freehost/bin/python experiments/issue16/run_benchmark.py
```

## Consequences for the catalogue

- No quantized profile is added to the supported catalogue: the
  bitsandbytes path in `remote_agent.py` is implemented and unit-tested
  (loader kwargs, compatibility rejection, no-fallback), but it is **not**
  live-validated, so per #18/#20 it must not be advertised as supported.
- Profile RAM/VRAM numbers in `config.py` remain the previously measured
  T4 VRAM values (2026-12-09, recorded in the README) plus estimates,
  clearly tagged in `resources_source`; nothing in this change re-measures
  them.
- Live gates still owed: cold download bytes/time and disk high-water,
  warm reuse timing, interrupted-download recovery on the VM, peak
  RAM/VRAM vs predicted, TTFT/decode throughput for fp16 vs bnb-4bit, and
  an end-to-end OpenAI + Anthropic run against a quantized load through
  the local API.
