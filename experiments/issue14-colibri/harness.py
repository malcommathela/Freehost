from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

THRESHOLDS = {
    "declared_before_performance_runs": True,
    "go_decode_tokens_per_s_min": 5.0,
    "go_ttft_s_max": 10.0,
    "conditional_decode_tokens_per_s_min": 0.5,
    "conditional_ttft_s_max": 60.0,
    "max_trial_cv": 0.30,
    "min_trials_for_viable": 3,
    "safety_reserve_bytes": 20 * 1024**3,
}
SECRET_PATTERNS = [
    re.compile(r"(?i)(hf_token|hf_[a-z0-9]{10,}|authorization:\s*bearer\s+)\S+"),
    re.compile(r"(?i)(token|api[_-]?key|password|secret)=([^&\s]+)"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
]


class DiskReserveViolation(RuntimeError):
    pass


class CacheCapExceeded(RuntimeError):
    pass


def redact(text: str) -> str:
    out = text
    for pat in SECRET_PATTERNS:
        out = pat.sub(lambda m: (m.group(1) + "<redacted>") if m.lastindex and m.lastindex >= 1 and "bearer" in m.group(0).lower() else "<redacted>", out)
    return out


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int((p / 100.0) * (len(s) - 1))))
    return s[k]


def disk_free_bytes(path: str | Path) -> int:
    p = Path(path)
    while not p.exists():
        if p.parent == p:
            break
        p = p.parent
    return shutil.disk_usage(str(p)).free


def check_disk_guard(path: str | Path, reserve_bytes: int, cache_cap_bytes: int) -> dict:
    free = disk_free_bytes(path)
    projected_free = free - cache_cap_bytes
    ok = projected_free >= reserve_bytes
    info = {"free_bytes": free, "reserve_bytes": reserve_bytes, "cache_cap_bytes": cache_cap_bytes, "projected_free_after_cap_bytes": projected_free, "ok": ok}
    if not ok:
        raise DiskReserveViolation(f"disk guard: free={free} cap={cache_cap_bytes} reserve={reserve_bytes} projected={projected_free}")
    return info


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def deterministic_bytes(seed: bytes, offset: int, length: int) -> bytes:
    out = bytearray()
    pos = offset
    while len(out) < length:
        block = pos // 32
        within = pos % 32
        digest = hashlib.sha256(seed + block.to_bytes(8, "little")).digest()
        take = min(32 - within, length - len(out))
        out.extend(digest[within:within + take])
        pos += take
    return bytes(out)


class DeterministicSource:
    def __init__(self, size: int, seed: bytes = b"issue14-synthetic"):
        self.size = size
        self.seed = seed

    def fetch(self, offset: int, length: int) -> bytes:
        if offset < 0 or offset + length > self.size:
            raise ValueError("range out of bounds")
        return deterministic_bytes(self.seed, offset, length)


class MountedFileSource:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.fd = os.open(str(self.path), os.O_RDONLY)

    def fetch(self, offset: int, length: int) -> bytes:
        data = os.pread(self.fd, length, offset)
        if len(data) != length:
            raise IOError(f"short read at {offset}: got {len(data)} want {length}")
        return data

    def close(self) -> None:
        os.close(self.fd)


class BoundedChunkCache:
    def __init__(self, cache_dir: str | Path, cap_bytes: int, source, chunk_bytes: int = 1024 * 1024, verify: bool = True):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cap_bytes = cap_bytes
        self.source = source
        self.chunk_bytes = chunk_bytes
        self.verify = verify
        self.index: OrderedDict[int, dict] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.bytes_fetched = 0
        self.bytes_read = 0
        self.corruptions = 0
        self.current_bytes = 0
        self.high_water_bytes = 0
        self._scan_existing()

    def _chunk_path(self, idx: int) -> Path:
        return self.cache_dir / f"chunk-{idx:012d}.bin"

    def _scan_existing(self) -> None:
        for p in sorted(self.cache_dir.glob("chunk-*.bin")):
            try:
                idx = int(p.name[len("chunk-"):-len(".bin")])
            except ValueError:
                continue
            size = p.stat().st_size
            self.index[idx] = {"size": size}
            self.current_bytes += size
        self.high_water_bytes = self.current_bytes

    def _evict_until_fit(self, incoming: int) -> None:
        if incoming > self.cap_bytes:
            raise CacheCapExceeded(f"chunk/range {incoming} exceeds cache cap {self.cap_bytes}")
        while self.current_bytes + incoming > self.cap_bytes and self.index:
            idx, meta = self.index.popitem(last=False)
            try:
                self._chunk_path(idx).unlink(missing_ok=True)
                (self.cache_dir / f"chunk-{idx:012d}.sha256").unlink(missing_ok=True)
            except OSError:
                pass
            self.current_bytes -= meta["size"]
            self.evictions += 1

    def _load_chunk(self, idx: int) -> bytes | None:
        meta = self.index.get(idx)
        if meta is None:
            return None
        p = self._chunk_path(idx)
        try:
            data = p.read_bytes()
        except OSError:
            self.index.pop(idx, None)
            return None
        if self.verify:
            sha_path = self.cache_dir / f"chunk-{idx:012d}.sha256"
            try:
                expected = sha_path.read_text(encoding="utf-8").strip()
            except OSError:
                expected = ""
            if expected and sha256_bytes(data) != expected:
                self.corruptions += 1
                self.index.pop(idx, None)
                self.current_bytes -= meta["size"]
                p.unlink(missing_ok=True)
                sha_path.unlink(missing_ok=True)
                return None
        self.index.move_to_end(idx)
        return data

    def _store_chunk(self, idx: int, data: bytes) -> None:
        self._evict_until_fit(len(data))
        p = self._chunk_path(idx)
        p.write_bytes(data)
        if self.verify:
            (self.cache_dir / f"chunk-{idx:012d}.sha256").write_text(sha256_bytes(data), encoding="utf-8")
        self.index[idx] = {"size": len(data)}
        self.current_bytes += len(data)
        self.high_water_bytes = max(self.high_water_bytes, self.current_bytes)

    def read_range(self, offset: int, length: int) -> bytes:
        if length < 0:
            raise ValueError("negative length")
        self.bytes_read += length
        out = bytearray()
        pos = offset
        remaining = length
        while remaining > 0:
            idx = pos // self.chunk_bytes
            within = pos % self.chunk_bytes
            want = min(self.chunk_bytes - within, remaining)
            data = self._load_chunk(idx)
            if data is None:
                self.misses += 1
                fetched = self.source.fetch(idx * self.chunk_bytes, min(self.chunk_bytes, getattr(self.source, "size", idx * self.chunk_bytes + self.chunk_bytes) - idx * self.chunk_bytes) if hasattr(self.source, "size") else self.chunk_bytes)
                self.bytes_fetched += len(fetched)
                self._store_chunk(idx, fetched)
                data = fetched
            else:
                self.hits += 1
            out.extend(data[within:within + want])
            pos += want
            remaining -= want
        return bytes(out)

    def clear(self) -> None:
        for idx in list(self.index):
            self._chunk_path(idx).unlink(missing_ok=True)
            (self.cache_dir / f"chunk-{idx:012d}.sha256").unlink(missing_ok=True)
        self.index.clear()
        self.current_bytes = 0

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
            "evictions": self.evictions,
            "bytes_fetched": self.bytes_fetched,
            "bytes_read": self.bytes_read,
            "current_bytes": self.current_bytes,
            "high_water_bytes": self.high_water_bytes,
            "cap_bytes": self.cap_bytes,
            "corruptions": self.corruptions,
            "within_cap": self.current_bytes <= self.cap_bytes and self.high_water_bytes <= self.cap_bytes,
        }


def expert_like_trace(seed: int, n_tokens: int, layers: int, topk: int, experts_per_layer: int, expert_bytes: int, file_size: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    trace: list[tuple[int, int]] = []
    slot = max(1, file_size // max(1, layers * experts_per_layer))
    for _ in range(n_tokens):
        for layer in range(layers):
            chosen = rng.sample(range(experts_per_layer), min(topk, experts_per_layer))
            for e in chosen:
                base = (layer * experts_per_layer + e) * slot
                offset = base + rng.randrange(max(1, slot - expert_bytes)) if slot > expert_bytes else base
                trace.append((offset, expert_bytes))
    return trace


def run_trace(cache: BoundedChunkCache, trace: list[tuple[int, int]], verify_hashes: bool = False) -> dict:
    lat_ms: list[float] = []
    fetched_before = cache.bytes_fetched
    hashes_ok = True
    started = time.perf_counter()
    for offset, length in trace:
        t0 = time.perf_counter()
        data = cache.read_range(offset, length)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if verify_hashes:
            expected = cache.source.fetch(offset, length) if isinstance(cache.source, DeterministicSource) else None
            if expected is not None and data != expected:
                hashes_ok = False
    elapsed = time.perf_counter() - started
    fetched = cache.bytes_fetched - fetched_before
    stats = cache.stats()
    return {
        "reads": len(trace),
        "bytes_read": sum(n for _, n in trace),
        "bytes_fetched": fetched,
        "elapsed_s": round(elapsed, 6),
        "fetched_throughput_mib_s": round((fetched / 1048576) / elapsed, 3) if elapsed > 0 else 0.0,
        "latency_p50_ms": round(percentile(lat_ms, 50), 3),
        "latency_p95_ms": round(percentile(lat_ms, 95), 3),
        "latency_max_ms": round(max(lat_ms) if lat_ms else 0.0, 3),
        "hashes_ok": hashes_ok,
        "cache": stats,
    }


def parse_safetensors_header(fd: int) -> dict:
    raw_len = os.pread(fd, 8, 0)
    if len(raw_len) != 8:
        raise IOError("short safetensors header length")
    hlen = int.from_bytes(raw_len, "little")
    if hlen <= 0 or hlen > 512 * 1024 * 1024:
        raise ValueError(f"bad header length {hlen}")
    hdr = os.pread(fd, hlen, 8)
    return {"header_len": hlen, "data_start": 8 + hlen, "tensors": json.loads(hdr.decode("utf-8"))}


def env_snapshot() -> dict:
    info: dict = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        info["disk_free_bytes_root"] = disk_free_bytes("/")
    except Exception:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                info["ram_total_kb"] = int(line.split()[1])
            if line.startswith("MemAvailable:"):
                info["ram_available_kb"] = int(line.split()[1])
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        info["nvidia_smi"] = redact(out.stdout.strip()) if out.returncode == 0 else ""
    except Exception as exc:
        info["nvidia_smi"] = ""
        info["nvidia_smi_error"] = redact(str(exc))
    return info


def peak_rss_bytes() -> int:
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return 0


def probe_mount(mount_root: str | Path, max_files: int = 142, ranges_per_kind: int = 3, range_bytes: int = 4 * 1024 * 1024, concurrency: int = 4) -> dict:
    root = Path(mount_root)
    files = sorted(p for p in root.iterdir() if p.name.endswith(".safetensors"))
    result: dict = {
        "mount_root": str(root),
        "safetensors_files": len(files),
        "files_stat_only": [],
        "header_discovery": [],
        "cold_reads": [],
        "warm_reads": [],
        "mmap_test": {},
        "concurrent_reads": [],
        "errors": [],
    }
    total_size = 0
    for p in files:
        st = p.stat()
        total_size += st.st_size
        result["files_stat_only"].append({"name": p.name, "size": st.st_size})
    result["total_safetensors_bytes"] = total_size
    targets: list[dict] = []
    discovery_start = time.perf_counter()
    for p in files[:max_files]:
        try:
            fd = os.open(str(p), os.O_RDONLY)
            try:
                hdr = parse_safetensors_header(fd)
            finally:
                os.close(fd)
            tensors = hdr["tensors"]
            names = [n for n in tensors if n != "__metadata__"]
            result["header_discovery"].append({"file": p.name, "header_len": hdr["header_len"], "tensor_count": len(names)})
            if len(targets) < ranges_per_kind * 4:
                ranked = []
                for name in names:
                    meta = tensors[name]
                    offs = meta.get("data_offsets") or [0, 0]
                    size = int(offs[1]) - int(offs[0])
                    ranked.append((size, name, meta, offs))
                ranked.sort(reverse=True)
                for size, name, meta, offs in ranked:
                    start = hdr["data_start"] + int(offs[0])
                    length = min(range_bytes, size)
                    kind = "expert" if "expert" in name else "dense"
                    if length > 0 and sum(1 for t in targets if t["kind"] == kind) < ranges_per_kind * 2:
                        targets.append({"file": p.name, "tensor": name, "kind": kind, "offset": start, "length": length})
                    if len(targets) >= ranges_per_kind * 4:
                        break
        except Exception as exc:
            result["errors"].append({"file": p.name, "stage": "header", "error": redact(str(exc))})
    result["header_discovery_s"] = round(time.perf_counter() - discovery_start, 6)
    result["targets"] = targets

    def timed_read(t: dict) -> dict:
        path = root / t["file"]
        fd = os.open(str(path), os.O_RDONLY)
        try:
            t0 = time.perf_counter()
            data = os.pread(fd, t["length"], t["offset"])
            elapsed = time.perf_counter() - t0
            return {"file": t["file"], "tensor": t["tensor"], "kind": t["kind"], "offset": t["offset"], "length": len(data), "elapsed_ms": round(elapsed * 1000, 3), "throughput_mib_s": round((len(data) / 1048576) / elapsed, 3) if elapsed > 0 else 0.0, "sha256": sha256_bytes(data), "ok": len(data) == t["length"]}
        except Exception as exc:
            return {"file": t["file"], "tensor": t["tensor"], "kind": t["kind"], "error": redact(str(exc)), "ok": False}
        finally:
            os.close(fd)

    result["cold_reads"] = [timed_read(t) for t in targets]
    result["warm_reads"] = [timed_read(t) for t in targets]
    result["repeat_identical"] = all(c.get("sha256") == w.get("sha256") for c, w in zip(result["cold_reads"], result["warm_reads"])) if targets else False
    if targets:
        t = targets[0]
        try:
            with open(root / t["file"], "rb") as fh:
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    t0 = time.perf_counter()
                    data = mm[t["offset"]:t["offset"] + t["length"]]
                    elapsed = time.perf_counter() - t0
                    result["mmap_test"] = {"ok": True, "file": t["file"], "offset": t["offset"], "length": len(data), "elapsed_ms": round(elapsed * 1000, 3), "sha256_matches_repeat": sha256_bytes(data) == result["cold_reads"][0].get("sha256")}
                finally:
                    mm.close()
        except Exception as exc:
            result["mmap_test"] = {"ok": False, "error": redact(str(exc))}
    if targets and concurrency > 1:
        batch = (targets * concurrency)[: max(len(targets), concurrency)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            outs = list(ex.map(timed_read, batch))
        elapsed = time.perf_counter() - t0
        result["concurrent_reads"] = {"concurrency": concurrency, "elapsed_s": round(elapsed, 6), "reads": len(outs), "ok": sum(1 for o in outs if o.get("ok")), "bytes": sum(o.get("length", 0) for o in outs), "throughput_mib_s": round((sum(o.get("length", 0) for o in outs) / 1048576) / elapsed, 3) if elapsed > 0 else 0.0}
    return result


def decide(trial_metrics: list[dict], integrity_ok: bool, cap_respected: bool, reserve_intact: bool) -> str:
    if not integrity_ok or not cap_respected or not reserve_intact:
        return "NO-GO"
    decodes = [m["decode_tokens_per_s"] for m in trial_metrics if "decode_tokens_per_s" in m]
    ttfts = [m["ttft_s"] for m in trial_metrics if "ttft_s" in m]
    if len(decodes) < THRESHOLDS["min_trials_for_viable"]:
        return "NO-GO (insufficient comparable trials for a viable claim)"
    med_decode = statistics.median(decodes)
    med_ttft = statistics.median(ttfts) if ttfts else float("inf")
    cv = (statistics.pstdev(decodes) / statistics.mean(decodes)) if len(decodes) > 1 and statistics.mean(decodes) > 0 else 0.0
    if med_decode >= THRESHOLDS["go_decode_tokens_per_s_min"] and med_ttft <= THRESHOLDS["go_ttft_s_max"] and cv <= THRESHOLDS["max_trial_cv"]:
        return "GO"
    if med_decode >= THRESHOLDS["conditional_decode_tokens_per_s_min"] and med_ttft <= THRESHOLDS["conditional_ttft_s_max"]:
        return "CONDITIONAL GO"
    return "NO-GO"


def synthetic_run(cap_bytes: int, reserve_bytes: int, trials: int, seed: int, cache_root: Path, virtual_size: int = 512 * 1024 * 1024, chunk_bytes: int = 4 * 1024 * 1024) -> dict:
    guard = check_disk_guard(cache_root, reserve_bytes, cap_bytes)
    runs = []
    for i in range(trials):
        cache_dir = cache_root / f"trial-{i}"
        source = DeterministicSource(virtual_size)
        cache = BoundedChunkCache(cache_dir, cap_bytes, source, chunk_bytes=chunk_bytes)
        trace = expert_like_trace(seed + i, n_tokens=2, layers=8, topk=4, experts_per_layer=32, expert_bytes=2 * 1024 * 1024, file_size=virtual_size)
        res = run_trace(cache, trace, verify_hashes=True)
        res["disk_high_water_bytes"] = cache.high_water_bytes
        res["peak_rss_bytes"] = peak_rss_bytes()
        runs.append(res)
        cache.clear()
    return {"guard": guard, "runs": runs, "synthetic": True, "note": "deterministic local source; not a Colab measurement"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_syn = sub.add_parser("synthetic")
    p_syn.add_argument("--cache-root", default="experiments/issue14-colibri/.cache-synthetic")
    p_syn.add_argument("--cap-mb", type=int, default=64)
    p_syn.add_argument("--reserve-gb", type=int, default=1)
    p_syn.add_argument("--trials", type=int, default=3)
    p_syn.add_argument("--seed", type=int, default=14)
    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--mount", required=True)
    p_probe.add_argument("--max-files", type=int, default=142)
    p_probe.add_argument("--ranges-per-kind", type=int, default=3)
    p_probe.add_argument("--range-mb", type=int, default=4)
    p_probe.add_argument("--concurrency", type=int, default=4)
    p_probe.add_argument("--out", default="")
    p_guard = sub.add_parser("guard")
    p_guard.add_argument("--path", default=".")
    p_guard.add_argument("--cap-gb", type=float, default=8)
    p_guard.add_argument("--reserve-gb", type=float, default=20)
    args = parser.parse_args(argv)
    if args.cmd == "synthetic":
        out = synthetic_run(args.cap_mb * 1024 * 1024, args.reserve_gb * 1024**3, args.trials, args.seed, Path(args.cache_root))
        print(json.dumps(redact(json.dumps(out, indent=2)), indent=2))
        return 0
    if args.cmd == "probe":
        out = probe_mount(args.mount, args.max_files, args.ranges_per_kind, args.range_mb * 1024 * 1024, args.concurrency)
        out["env"] = env_snapshot()
        out["peak_rss_bytes"] = peak_rss_bytes()
        text = json.dumps(out, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(redact(text))
        return 0
    if args.cmd == "guard":
        info = check_disk_guard(args.path, int(args.reserve_gb * 1024**3), int(args.cap_gb * 1024**3))
        print(json.dumps(info, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
