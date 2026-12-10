# Issue #14 — Colibrì + Hugging Face lazy-storage feasibility experiment

## Decision: NO-GO

Remote lazy expert paging of GLM-5.2 through `hf-mount` on Colab is **not viable** for
interactive FreeHost use, on either the CPU or T4 Colab runtime tested. The real
Colibrì engine never reached generation in 900 s (CPU build) or 600 s (CUDA build)
attempts against the mounted model. Measured cold expert-read throughput and the
upstream ~11 GB/token expert traffic imply a floor of roughly **3 minutes per token**
even under optimistic parallel-read assumptions. The existing Transformers runtime
on the same T4 class hardware loads in ~42 s cold / ~9 s warm and decodes at
24–33 tokens/s. No production change is recommended.

This experiment changed no production runtime, API, or model catalogue behavior.

## Predeclared thresholds (recorded in `harness.py` before any Colab performance run)

Justification: FreeHost serves interactive coding-agent turns where a user waits on
first output and then on tool loops. A backend that cannot produce the first token
within seconds, or sustain single-digit tokens/s, breaks that loop regardless of
model quality. The existing T4 Transformers baseline measures TTFT well under 1 s
in-process and 24–33 tok/s.

| Gate | Threshold |
|---|---|
| GO decode | median ≥ 5.0 tok/s over ≥3 comparable trials, CV ≤ 0.30 |
| GO TTFT | median ≤ 10 s |
| CONDITIONAL | decode ≥ 0.5 tok/s and TTFT ≤ 60 s (works, but only for batch/offline use or a different tier) |
| NO-GO | anything else, or any integrity/cap/reserve failure |

Measured Colibrì TTFT: **>900 s** (engine never reached generation). Decision by
the predeclared rule: **NO-GO**, not CONDITIONAL (fails the 0.5 tok/s / 60 s floor
by more than an order of magnitude).

## Pinned inputs

| Component | Pin |
|---|---|
| Colibrì upstream | `JustVugg/colibri` @ `3f367b9bd0b426db1856948c0df94219e1b1a0b7` |
| GLM-5.2 int4 container (engine input) | `mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp` @ `6bbb01ed3e515a8730b694dfae73aadfd6774581`, 142 safetensors shards, 429.3 GB |
| GLM-5.3 int4 container (metadata only) | `Justvugg/GLM-5.3-colibri-int4-g64` @ `3930f4bb756e6586e6103d57b42c9b0a7bbf6f4c`, 419.3 GB |
| Small-repo validation | `openai-community/gpt2` @ `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| Baseline model | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| hf-mount | v0.15.0 release binaries (`hf-mount`, `hf-mount-fuse`, `hf-mount-nfs`) |

No full model download occurred anywhere. The largest bytes ever fetched in one
trial were the ~9.6 GB of xet chunks that `hf-mount` pulls while reading shard
headers (see Fetch amplification). Disk guard: 20 GiB safety reserve declared
apriori; every trial's free-disk stayed ≥ 89 GB on CPU VM / ≥ 105 GB on T4 after
the largest caches.

## Runtimes measured

| Runtime | Spec |
|---|---|
| Colab CPU (session `exp14`, released) | 2 cores, 13.3 GB RAM, 115.7 GB disk, `/dev/fuse` present, root; T4 allocation returned HTTP 503 on repeated attempts, L4 not entitled |
| Colab GPU (session `exp14gpu`, released) | Tesla T4 15,360 MiB, driver 580.82.07, 2 cores, 13.6 GB RAM, 120.9 GB disk; nvcc 13.0.88 |
| WSL2 Ubuntu (local cross-check) | 8 cores, ~8 GB RAM, FUSE backend |

Both sessions were stopped and verified absent (`colab sessions` → none) at the end.

## Upstream source findings (compatibility matrix)

Engine for GLM-5.2/5.3 is `c/colibri.c` in the pinned tree; GLM-5.3-Flash is a
**separate** engine (`c/glm53.c`, its own `GLM53_*` env knobs) and was not
conflated with the main engine. The engine does **not** read the bf16
`zai-org/GLM-5.2` repo (282 shards, 1.51 TB) nor the FP8 source directly at
runtime: it reads a pre-converted **int4 group-scaled container**
(`out-*.safetensors` + `out-mtp-*.safetensors`, tensor format resolved by byte
arithmetic in `qt_resolve_fmt`, `docs/FORMATS.md`).

| Question | Finding | Evidence |
|---|---|---|
| Startup reads | Directory scan of the model dir, then per-shard header `pread` (8-byte len + JSON header) for every shard before any tensor loads | `c/st.h` `st_init_multi` (line 776), header loop lines ~837–847 |
| Normal expert reads | `pread` of exact expert tensor ranges into RAM slabs; expert LRU cache lives in **RAM**, sized by `RAM_GB`/cap (`ecap`/layer) | `c/st.h` `st_pread_full` (line 503), `st_pread_once` (line 317); `c/colibri.c` expert cache lines 557, 2921, RAM clamp ~13480 |
| mmap mode | Opt-in `COLI_MMAP=1`: whole shard mapped once per fd (`map_of_fd`, `mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0)`), experts become zero-copy views into the mapping; page cache is the cache | `c/colibri.c` lines 3247–3295; gate at line 14359 |
| Trunk (dense) | Resident `pread` loads by default; opt-in mmap views under `TRUNK_RESIDENT_LAYERS` (CPU-only, refuses GPU backends) | `c/colibri.c` lines 2447–2638, 2958–3016 |
| O_DIRECT | Optional twin fds per shard (`DIRECT=1`, default off); open failure falls back to buffered reads | `c/st.h` lines 336–348; `c/colibri.c` line 1556 |
| io_uring | Opt-in `URING=1`; explicitly incompatible with `COLI_MMAP=1` | `c/colibri.c` line 14484 |
| Upstream storage guidance | "keep the model on fast storage (NVMe/ext4), never on /mnt/c or a network mount" | `c/setup.sh` final output (also reproduced live on Colab) |
| RAM floor | Project docs: 8 GB minimum, 16 GB+ recommended; resident dense ≈ 9.9 GB for GLM-5.2 int4 | README, `docs/benchmarks.md` |
| Colab cgroup | `coli doctor` memory-budget detection **fails** in the Colab cgroup namespace (`unsupported cgroup mount root`), skipping shard/storage/placement checks | Live run, below |

Unknowns not resolved (and not needed for the decision): exact per-token expert
working set for chat prompts (upstream states ~11 GB/token cold), and whether a
smaller Colibrì-supported MoE (e.g. a Flash variant container) would change the
arithmetic — its container is still hundreds of GB, so the same remote-paging
physics applies.

## Live measurements

### Small repo mechanics (gpt2, Colab CPU, 256 MiB chunk cache, 3 trials each)

| Backend | Cold 4 MiB read median | Header (1 file) | Repeat identical | mmap |
|---|---|---|---|---|
| FUSE | ~0.98 s (~4.1 MiB/s) | ~1.1 s | yes (3/3) | ok |
| NFS | ~0.70 s (~6 MiB/s) | ~1.0 s | yes (3/3) | ok |

Fetch amplification (hf-mount metrics): ~124–131 MB fetched from remote storage
for ~24 MB of requested ranges plus one 14 KB header (~5×). Warm reads: ~2 ms
(kernel page cache).

### GLM-5.2 container (142 shards, 429.3 GB stat-only)

FUSE backend, chunk cache. Three comparable trials at 8 GiB cap (CPU VM), plus
32 GiB and no-cache single trials, plus one 8 GiB trial on the T4 VM:

| Trial | Header discovery (142 files) | Cold expert 4 MiB median | Cache used | Remote bytes fetched (metrics) |
|---|---|---|---|---|
| 8 GiB t1 | 111.8 s | 3.52 MiB/s | 8,589,838,876 B (≤ cap) | 9,579,606,201 B |
| 8 GiB t2 | 102.4 s | 3.60 MiB/s | 8,589,587,711 B (≤ cap) | — |
| 8 GiB t3 | 103.9 s | 3.88 MiB/s | 8,585,784,082 B (≤ cap) | — |
| 32 GiB | 102.2 s | 4.11 MiB/s | 9,467,304,118 B | — |
| no disk cache | 90.5 s | 4.21 MiB/s | 0 | counters absent (no cache) |
| 8 GiB on T4 VM | 89.7 s | 3.02 MiB/s | 8,589,806,084 B (≤ cap) | 9,473,864,802 B |

All trials: repeat reads byte-identical, mmap slice hash
matches, warm reads ~1.6–2.3 ms, probe peak RSS ~44 MB.

**Fetch amplification is the dominant surprise:** reading 142 headers totaling
~15 MB of requested bytes caused hf-mount/xet to fetch **~9.5 GB** from remote
storage (~65 MB per shard), filling an 8 GiB cache during discovery alone and
evicting before a single expert is read. A 32 GiB cap holds this trace; an 8 GiB
cap does not. Larger caps do not speed discovery (102 s at 8 GiB ≈ 102 s at
32 GiB ≈ 90 s uncached) because the bottleneck is per-request latency/throughput,
not cache capacity.

### NFS backend on the GLM repo: broken listing (CPU VM)

Mounting the same repo via NFS succeeded for gpt2 (1 shard) but directory listing
of the 149-entry GLM repo **looped unboundedly in the client**: `os.listdir`
grew Python's anonymous RSS to 12.4 GB and the kernel OOM-killed the process
(dmesg captured); cache stayed at 12 KB — no data was ever fetched. Colibrì's
loader begins with a directory scan, so the documented-recommended NFS backend
is unusable for this repo size on this runtime. FUSE works and was used for all
GLM results above.

### Engine-path disk benchmark (upstream `iobench` on mounted shard)

```
buffered 19 MB × 64 reads, 8 threads: 1.3 GB in 24.80 s → 0.05 GB/s
O_DIRECT 19 MB × 64 reads, 8 threads: 1.3 GB in 20.46 s → 0.06 GB/s
```

This is the most engine-like aggregate the mount achieves. Cold-token floor:
~10.8 GB of expert bytes/token ÷ ~0.055 GB/s ≈ **196 s/token**, before prefill
(which upstream notes routes to essentially every expert). Single-stream remote
reads measured ~3.5–4 MiB/s are far worse.

### Real engine attempts (the compatibility gate)

| Attempt | Result |
|---|---|
| Build CPU engine on Colab (`make colibri ARCH=native`, gcc 13) | OK (1.4 MB binary) |
| `coli doctor --model <FUSE mount>` | path/config/family/tokenizer/engine OK; **FAIL `memory.ram`: unsupported cgroup mount root** in Colab namespace; shard/storage/placement checks skipped. Still fetched 9.1 GB during checks |
| `coli run --model <mount> --ram 8 --gpu none --ngen 1 "hi"` (CPU build) | **Timed out at 900 s** (exit 124) during init; ~4.9 GB additional remote fetches; no generation |
| Build CUDA engine (`make colibri CUDA=1`, nvcc 13.0) | OK (16 MB binary) — but CUDA 13 gencode starts at sm_80, T4 is sm_75 |
| `coli run --model <mount> --ram 8 --ngen 1 "hi"` (CUDA build, T4 VM) | **Timed out at 600 s** (exit 124) during init; VRAM 0 MiB after kill; no generation, no CUDA kernel error surfaced |

No fake inference result is claimed: the engine cannot initialize against the
remote mount within any interactive budget. This matches upstream's own
guidance against network mounts.

### Recovery and eviction (gpt2, 32 MiB cache, FUSE)

- Read 4 MiB range → SHA256 recorded. Read 24 spread ranges (fetch volume ≫
  cache) → cache used 32,509,878 B ≤ 33,554,432 B cap.
- Re-read original range: identical hash.
- Stop daemon → reads fail cleanly (`FileNotFoundError`, mount gone), no stale
  or corrupt bytes returned.
- Remount with the **same** cache dir → identical hash (2.02 s).
- Local harness tests additionally prove bounded eviction and corruption
  detection/refetch against a deterministic source (`tests/test_issue14_harness.py`).

### Baseline: existing Transformers runtime (same Colab class)

| Runtime | Cold load | Warm load | TTFT | Decode | VRAM | Deterministic |
|---|---|---|---|---|---|---|
| T4, Qwen2.5-1.5B fp16 (this experiment, 3+3 trials) | 41.7 s | 9.2 s | 0.04–1.07 s | 24–33 tok/s | 3.1 GB | identical output 6/6 |
| CPU VM, Qwen2.5-1.5B fp32 (this experiment, 3 trials) | 53.7 s (incl. direct 3 GB download) | 6.5 s | — (8 tok total ≈8.6 s) | ~0.93 tok/s incl. prefill | — (RSS 10.0 GB) | identical 3/3 |

Note the contrast in download paths: direct Hub download of the 3 GB baseline
model completed inside the 53.7 s cold load (~60 MB/s sequential), while
hf-mount random-range reads top out near the same ~55 MiB/s aggregate only with
parallel 19 MB reads — and at ~4 MiB/s for the 4–6 MiB expert-sized reads the
engine actually issues. Sequential bandwidth is not the constraint; **random
access latency × 11 GB/token** is.

## Limitations

- T4 allocation was initially unavailable (HTTP 503); most GLM probes ran on the
  CPU VM. A confirmatory T4-VM trial showed the same header time, cold-read
  throughput, fetch volume, and cap behavior, so the conclusion is not
  CPU-VM-specific. GPU *generation* speed is irrelevant here because the engine
  never finishes loading weights over the mount.
- The mmap test exercised warm pages (reads preceded it); cold page-fault
  latency over FUSE was not isolated. `COLI_MMAP=1` engine mode was not run
  end-to-end (init already exceeds budget in the default pread path, and mmap
  does not change the bytes that must cross the network).
- One concurrent-read subtest in `remote_cold.py` was xorb-contaminated
  (adjacent expert tensors share fetched chunks) and is excluded from the
  conclusions; `iobench` randomized reads are the aggregate evidence used.
- Engine stdout is heavily buffered when redirected; the 900 s/600 s timeouts
  are bounded by wall-clock + hf-mount metrics, not by engine progress lines.
- Free-tier Colab limits (2 cores, ~13 GB RAM, session expiry, no persistent
  disk) are part of the tested profile. A paid tier changes cores/RAM, not the
  ~55 MiB/s remote random-read ceiling or the 11 GB/token traffic.

## Recommendation

1. **NO-GO for Colibrì-on-hf-mount on Colab** (any backend, any tested cache
   size). Do not open the follow-up integration issue for this path.
2. Keep the current Transformers-on-T4 architecture (Qwen profiles in
   `src/freehost/config.py`), already verified end-to-end.
3. If a large MoE is revisited, the evidence-based precondition is local NVMe
   storage plus ≥32 GB RAM (the class of machine upstream benchmarks on), i.e.
   a different hardware profile — not a remote mount on a free-tier VM. On such
   a machine the next experiment should re-run this harness's probe phase
   unchanged; the GO thresholds above still apply.
4. `hf-mount` FUSE + chunk cache itself works correctly (integrity, bounded
   cache, recovery all verified); it is simply the wrong tool for latency-bound
   random expert paging. The NFS backend additionally has a directory-listing
   failure on many-file repos that may be worth reporting upstream.

## Reproduce

From WSL2 (Ubuntu) with the Colab CLI authenticated:

```bash
bash experiments/issue14-colibri/run_live.sh        # provision session, upload harness
# then, per REPORT tables:
#   colab ssh -s exp14 -- bash -lc 'bash /content/exp14/remote_probe.sh fuse mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp 6bbb01ed3e515a8730b694dfae73aadfd6774581 8589934592 1 142 4 glm52-fuse-8g-t1'
#   colab ssh -s exp14 -- bash -lc 'timeout 900 ./coli run --model <mount> --ram 8 --gpu none --ngen 1 --temp 0 "hi"'
#   colab ssh -s exp14gpu -- bash -lc 'python3 /content/exp14/remote_baseline.py'
bash experiments/issue14-colibri/cleanup.sh         # unmount, stop daemons, remove experiment caches
python3 experiments/issue14-colibri/aggregate_results.py   # rebuild results.json from raw/
pytest tests/test_issue14_harness.py                # harness unit tests (cap/eviction/integrity/redaction/guard)
```

Raw machine-readable measurements: `experiments/issue14-colibri/results.json`
plus per-trial JSON/metrics/logs under `experiments/issue14-colibri/raw/`.
No production code was changed; `git status` on `src/` is clean apart from
line-ending noise.
