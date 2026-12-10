from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

PATH = Path("/content/exp14/mnt-recovery/model.safetensors")
OFFSET = 100_000_000
LENGTH = 4 * 1024 * 1024


def read_hash(offset: int = OFFSET, length: int = LENGTH) -> dict:
    fd = os.open(str(PATH), os.O_RDONLY)
    try:
        t0 = time.perf_counter()
        data = os.pread(fd, length, offset)
        elapsed = time.perf_counter() - t0
        return {"offset": offset, "length": len(data), "elapsed_s": round(elapsed, 4), "sha256": hashlib.sha256(data).hexdigest(), "ok": len(data) == length}
    finally:
        os.close(fd)


def main() -> int:
    mode = sys.argv[1]
    out: dict = {"mode": mode}
    if mode == "many":
        reads = []
        for i in range(24):
            reads.append(read_hash(OFFSET + i * 16 * 1024 * 1024))
        out["reads"] = reads
        out["all_ok"] = all(r["ok"] for r in reads)
    else:
        out["read"] = read_hash()
    text = json.dumps(out, indent=2)
    print(text, flush=True)
    Path(f"/content/exp14/raw/recovery-{mode}.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
