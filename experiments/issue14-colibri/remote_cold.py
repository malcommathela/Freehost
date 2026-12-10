from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/content/exp14")
import harness


def timed_pread(path: Path, offset: int, length: int) -> dict:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        t0 = time.perf_counter()
        data = os.pread(fd, length, offset)
        elapsed = time.perf_counter() - t0
        return {"file": path.name, "offset": offset, "length": len(data), "elapsed_s": round(elapsed, 4), "throughput_mib_s": round((len(data) / 1048576) / elapsed, 3) if elapsed > 0 else 0.0, "sha256": hashlib.sha256(data).hexdigest(), "ok": len(data) == length}
    finally:
        os.close(fd)


def main() -> int:
    root = Path(sys.argv[1])
    out: dict = {"mount": str(root), "setup": {}, "subtests": {}}
    files = sorted(root.glob("out-*.safetensors"))[:4]
    tensors = []
    t0 = time.perf_counter()
    for p in files:
        fd = os.open(str(p), os.O_RDONLY)
        try:
            hdr = harness.parse_safetensors_header(fd)
        finally:
            os.close(fd)
        for name, meta in hdr["tensors"].items():
            if "expert" in name:
                offs = meta["data_offsets"]
                tensors.append({"file": p.name, "tensor": name, "offset": hdr["data_start"] + int(offs[0]), "size": int(offs[1]) - int(offs[0])})
    tensors.sort(key=lambda t: -t["size"])
    out["setup"] = {"header_files": len(files), "expert_tensors_found": len(tensors), "largest": tensors[:3], "elapsed_s": round(time.perf_counter() - t0, 3)}
    picks = []
    seen_files = set()
    for t in tensors:
        if t["file"] not in seen_files or len(picks) < 8:
            picks.append(t)
            seen_files.add(t["file"])
        if len(picks) >= 16:
            break
    four_mib = 4 * 1024 * 1024
    seq_targets = picks[:8]
    t0 = time.perf_counter()
    seq = [timed_pread(root / t["file"], t["offset"], min(four_mib, t["size"])) for t in seq_targets]
    out["subtests"]["sequential_8x4mib_cold"] = {"elapsed_s": round(time.perf_counter() - t0, 4), "reads": seq, "aggregate_mib_s": round(sum(r["length"] for r in seq) / 1048576 / max(time.perf_counter() - t0, 1e-9), 3)}
    conc_targets = picks[8:16] if len(picks) >= 16 else picks[:8]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        conc = list(ex.map(lambda t: timed_pread(root / t["file"], t["offset"], min(four_mib, t["size"])), conc_targets))
    elapsed = time.perf_counter() - t0
    out["subtests"]["concurrent_8x4mib_cold"] = {"elapsed_s": round(elapsed, 4), "reads": conc, "aggregate_mib_s": round(sum(r["length"] for r in conc) / 1048576 / elapsed, 3) if elapsed else 0.0}
    big = tensors[0]
    full = timed_pread(root / big["file"], big["offset"], big["size"])
    out["subtests"]["full_largest_expert_tensor_cold"] = {"tensor": big, "read": full}
    span_offset = big["offset"]
    span = timed_pread(root / big["file"], span_offset, 64 * 1024 * 1024)
    out["subtests"]["sequential_64mib_span_warm_from_full_read"] = span
    text = json.dumps(out, indent=2)
    print(text)
    Path("/content/exp14/raw/cold-concurrent.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
