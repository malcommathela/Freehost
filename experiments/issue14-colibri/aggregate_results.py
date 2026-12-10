from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def parse_metrics(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("hf_mount_cache_") and "} " in line:
            name = line.split("{")[0]
            out[name] = float(line.rsplit(" ", 1)[1])
    return out


def summarize_probe(path: Path) -> dict:
    d = load_json(path)
    if d is None:
        return {"file": path.name, "missing_or_invalid": True}
    cold = d.get("cold_reads") or []
    expert = [r for r in cold if r.get("kind") == "expert"]
    dense = [r for r in cold if r.get("kind") == "dense"]
    return {
        "file": path.name,
        "safetensors_files": d.get("safetensors_files"),
        "header_discovery_s": d.get("header_discovery_s"),
        "repeat_identical": d.get("repeat_identical"),
        "mmap_ok": (d.get("mmap_test") or {}).get("ok"),
        "cold_expert_mib_s_median": round(statistics.median([r["throughput_mib_s"] for r in expert]), 3) if expert else None,
        "cold_dense_mib_s_median": round(statistics.median([r["throughput_mib_s"] for r in dense]), 3) if dense else None,
        "cold_expert_elapsed_ms": [round(r["elapsed_ms"]) for r in expert],
        "warm_elapsed_ms_median": round(statistics.median([r["elapsed_ms"] for r in d.get("warm_reads") or []]), 3) if d.get("warm_reads") else None,
        "peak_rss_bytes": d.get("peak_rss_bytes"),
        "env": d.get("env"),
    }


def main() -> int:
    probes = {}
    for sub in ("cpu", "gpu"):
        base = RAW / sub
        if not base.exists():
            continue
        for p in sorted(base.glob("probe-*.json")):
            probes[p.name] = summarize_probe(p)
        for p in sorted(base.glob("probe-*.log")):
            pass
    for p in sorted(RAW.glob("probe-*.json")):
        probes.setdefault(p.name, summarize_probe(p))
    local_probe = HERE / "raw-probe-glm52-local-fuse.json"
    results = {
        "issue": 14,
        "decision": "NO-GO",
        "thresholds_apriori": {
            "go_decode_tokens_per_s_min": 5.0,
            "go_ttft_s_max_s": 10.0,
            "conditional_decode_tokens_per_s_min": 0.5,
            "conditional_ttft_s_max_s": 60.0,
            "min_trials_for_viable": 3,
            "safety_reserve_bytes": 21474836480,
            "note": "Declared in harness.py THRESHOLDS before first Colab performance run.",
        },
        "pinned": {
            "colibri_commit": "3f367b9bd0b426db1856948c0df94219e1b1a0b7",
            "hf_mount_version": "v0.15.0",
            "glm52_container_repo": "mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp",
            "glm52_container_revision": "6bbb01ed3e515a8730b694dfae73aadfd6774581",
            "glm52_container_bytes": 429300000000,
            "glm53_container_repo": "Justvugg/GLM-5.3-colibri-int4-g64",
            "glm53_container_revision": "3930f4bb756e6586e6103d57b42c9b0a7bbf6f4c",
            "gpt2_repo": "openai-community/gpt2",
            "gpt2_revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
            "qwen_baseline_repo": "Qwen/Qwen2.5-1.5B-Instruct",
            "qwen_baseline_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        },
        "colab_cpu_vm": {"cores": 2, "ram_total_bytes": 13605818368, "disk_total_bytes": 115658190848, "disk_free_initial_bytes": 115552186368, "gpu": None, "dev_fuse": True},
        "colab_t4_vm": {"gpu": "Tesla T4", "vram_mib": 15360, "cores": 2, "ram_total_bytes": 13605810176, "disk_total_bytes": 120942624768, "disk_free_initial_bytes": 120838197248, "nvcc": "13.0.88", "dev_fuse": True},
        "glm_probes": probes,
        "local_wsl_glm_probe": summarize_probe(local_probe) if local_probe.exists() else None,
        "gpt2_backends": {},
        "engine_attempts": {
            "coli_doctor_cpu_vm": {"exit": 1, "fail": "memory.ram cgroup mount root unsupported in Colab namespace", "miss_bytes": 9109562593, "cache_used_bytes": 8100000000},
            "coli_run_cpu_vm_ngen1": {"timeout_s": 900, "exit": 124, "generation_reached": False},
            "coli_run_t4_cuda_build_ngen1": {"timeout_s": 600, "exit": 124, "generation_reached": False, "vram_used_mib_after_kill": 0},
        },
        "iobench_mounted_shard": {"buffered_gb_s": 0.05, "buffered_elapsed_s": 24.80, "direct_gb_s": 0.06, "direct_elapsed_s": 20.46, "block_mb": 19, "reads": 64, "threads": 8},
        "cold_token_floor_estimate": {"expert_bytes_per_token_gb": 10.8, "at_iobench_aggregate_gb_s": 0.055, "seconds_per_token_estimate": 196, "note": "Estimate from measured iobench aggregate; engine never reached generation in 900s/600s attempts."},
        "baselines": {},
        "recovery": {},
        "metrics_files": {},
    }
    gpu_base = RAW / "gpu" / "results-baseline.json"
    if gpu_base.exists():
        results["baselines"]["t4_transformers"] = load_json(gpu_base)
    cpu_base = RAW / "cpu" / "results-baseline-cpu.json"
    if cpu_base.exists():
        results["baselines"]["cpu_transformers"] = load_json(cpu_base)
    for p in sorted((RAW / "cpu").glob("recovery-*.json")):
        results["recovery"][p.name] = load_json(p)
    for p in sorted(RAW.rglob("metrics-*.txt")):
        key = f"{p.parent.name}/{p.name}"
        results["metrics_files"][key] = parse_metrics(p)
    for p in sorted(RAW.rglob("meta-*.json")):
        results.setdefault("meta", {})[f"{p.parent.name}/{p.name}"] = load_json(p)
    cold = load_json(RAW / "cpu" / "cold-concurrent.json")
    if cold:
        results["cold_concurrent"] = cold
    out = HERE / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} probes={len(probes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
