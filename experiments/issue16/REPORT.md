# Issue #20 benchmark report — GPU gates BLOCKED on T4 allocation; CPU cache-acquisition probe measured

## Summary

Local implementation and automated tests for #17/#19/#18 are complete
(158 tests). The GPU acceptance gates (#18 quantized validation on a real
GPU, #20 T4 cold/warm/TTFT/tokens-per-sec measurements, and the
through-the-API quantized run) remain **blocked on T4 allocation**. A
second live round (2026-12-11) narrowed the blocker and produced real
CPU-session measurements of the #17 acquisition path. No GPU numbers are
claimed anywhere below.

## Live attempts

Round 1: 8 T4 attempts → backend HTTP 503. L4 rejected (not entitled).

Round 2 (this report):

- T4: 10 further attempts (3 via `run_benchmark.py`, 1 with the default
  `freehost` session name, 6 spaced 60 s apart) → all HTTP 503 while
  allocating T4. **18 T4 attempts total, all 503.**
- G4: rejected (account not entitled), same as L4.
- CPU: allocates immediately (`Session READY`) — backend, auth, and CLI
  are healthy; the shortage is T4-specific capacity/entitlement.
- All sessions created for probes were stopped; final
  `colab sessions` → "No active sessions found on server."

## Measured on a real Colab CPU session (`cpu-probe-results.json`)

Versions: Python 3.13.18, torch 2.14.1+cpu, Transformers 5.24.1,
huggingface_hub 1.33.0. Model: `Qwen/Qwen2.5-1.5B-Instruct` at pinned
revision `989aa798…`, driven through the production
`remote_agent` functions.

| Measurement | Result |
|---|---|
| Metadata resolve (sha + artifact bytes) | sha matches pin; 3,098,973,447 bytes; 10.4 s |
| Interrupted download (killed after 4 s) | 1 incomplete file left behind |
| Cold `ensure_snapshot` (resume/complete + verify) | `cache_hit=false`, 23.3 s, `verify_problems=[]` |
| Warm `ensure_snapshot` | `cache_hit=true`, 0.005 s, same snapshot |
| Prune (`max_bytes=0`) | deleted inactive `org/other-model`; protected active snapshot survived |
| Cache footprint after fix (below) | 3,312,161,201 bytes = artifact 3,098,973,447 + ~213 MB leftover partial from the killed probe download |
| CPU load (`load_model`, fp32) | ready, 19.1 s, `cache_hit=true` |
| CPU generation (coding prompt, temp 0) | `def add` correct; TTFT 4.1 s; 2.28 tok/s (CPU — not comparable to T4) |

The leftover incomplete partial from the killed probe did not block the
completed snapshot (scoped verification) but is correctly counted in the
cache footprint.

## Bug found by live probing and fixed

huggingface_hub 1.33 stores large files in a shared Xet CAS
(`hub/blobs/…`) behind symlink chains. The original `_dir_bytes` skipped
symlinks, so `cache_usage` reported 13,010,945 bytes for a 3 GB model and
pruning would not have freed the CAS file. Fixed: inode-deduplicated
accounting that follows symlink chains, whole-root footprint totals, and
pruning now also deletes CAS files unreferenced by any remaining snapshot.
Post-fix probe reports 3,312,161,201 bytes (above). New unit test:
`test_cache_accounting_follows_blob_chains_to_shared_cas`.

## Still blocked (GPU)

- Cold/warm download + load timing on a T4, disk high-water mark on GPU
  sessions, peak RAM/VRAM vs predicted, TTFT/decode throughput fp16 vs
  bnb-4bit, and quantized validation (3 trials + tool-use through the
  actual FreeHost API). The harness in `run_benchmark.py` is ready and
  unchanged in method; re-run when T4 capacity returns:

```bash
~/.venvs/freehost/bin/python experiments/issue16/run_benchmark.py
```

## Consequences for the catalogue

- No quantized profile is added to the supported catalogue: the
  bitsandbytes path is implemented and unit-tested but not GPU-validated,
  so per #18/#20 it must not be advertised as supported.
- Profile RAM/VRAM numbers remain the previously measured T4 VRAM values
  (2026-12-09, README) plus estimates, tagged in `resources_source`;
  the CPU probe does not re-measure GPU requirements.
