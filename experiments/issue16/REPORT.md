# Issue #20 benchmark report — T4 smoke measured via browser session; full GPU gates still blocked on CLI allocation

## Summary

Local implementation and automated tests for #17/#19/#18 are complete
(161 tests). CLI T4 allocation remains blocked (HTTP 503 on every attempt,
including after disconnecting the browser session), but the account holder
ran `browser_smoke.py` inside a **browser-connected Colab T4 session** on
2026-12-11, producing genuine T4 measurements for fp16 vs bnb-4bit
(`browser-smoke-results.json`). That validates quantized load+generation
and VRAM on a real T4 (single trial per config). Still owed: ≥3 trials per
config, tool-use and through-the-API quantized runs, and the full
cold/warm benchmark via CLI allocation. A CPU-session probe of the #17
acquisition path was also measured (below).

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

## Measured on a real T4 via browser session (`browser-smoke-results.json`)

Run by the account holder in the Colab web UI (Tesla T4, compute
capability 7.5, CUDA 13.0, torch 2.14.1+cu130, Transformers 5.24.1,
huggingface_hub 1.33.0, bitsandbytes 0.50.2 for the 4-bit run) against
`Qwen/Qwen2.5-3B-Instruct` at revision `aa8e7253…`, one generation trial
per config (coding prompt, temperature 0, 12 completion tokens each):

| Measurement | fp16 | bnb-4bit |
|---|---|---|
| Status / device | ready / cuda (Tesla T4) | ready / cuda (Tesla T4) |
| Cache hit | false (cold) | true (same artifact reused) |
| Download time | 101.64 s | 0.0 s |
| Total load time (incl. download on cold) | 139.45 s | 35.91 s |
| Artifact bytes (resolved) | 6,183,464,935 | 6,183,464,935 (unchanged — runtime quantization) |
| Cache bytes after | 6,183,467,041 | 6,183,467,041 |
| Peak VRAM | 6,301,054,976 B | 2,107,546,624 B (~3× less) |
| Peak RSS | 9,756,749,824 B | 7,315,382,272 B |
| TTFT | 1103.4 ms | 964.7 ms |
| Decode throughput | 23.4 tok/s | 12.87 tok/s (slower — dequant overhead; tiny 12-token sample, treat as indicative) |
| Generation check | `def add` correct | `def add` correct |

Consequence: `qwen2.5-3b-instruct-bnb4` added to the catalogue
(selectable by ID, **not** a consumer/setup default) with min VRAM
2,400,000,000 B and min RAM 9 GiB from these peaks. Remaining gaps for
that profile: ≥3 comparable trials, tool-use check, and an end-to-end run
through the local OpenAI/Anthropic API.

## Still blocked (GPU, CLI allocation)

- Full cold/warm benchmark (all configs, ≥3 trials, disk high-water,
  peak-vs-predicted across profiles) via `run_benchmark.py` — CLI T4
  allocation returns HTTP 503 for this account (22+ attempts, including
  after disconnecting the browser session; web UI allocation works).
  Re-run when CLI capacity returns:

```bash
~/.venvs/freehost/bin/python experiments/issue16/run_benchmark.py
```

## Consequences for the catalogue

- `qwen2.5-3b-instruct-bnb4` is added based on the browser T4 smoke
  above (load + generation + measured peaks, single trial). It is not a
  consumer/setup default, and docs state plainly that tool-use/API
  revalidation and ≥3-trial evidence are still pending.
- Other profiles' RAM/VRAM numbers remain the previously measured T4
  VRAM values (2026-12-09, README) plus estimates, tagged in
  `resources_source`; neither probe re-measures them.
