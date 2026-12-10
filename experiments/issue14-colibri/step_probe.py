from __future__ import annotations

import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, "/content/exp14")
import harness


def rss_mb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def main() -> int:
    root = Path(sys.argv[1])
    max_files = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    print("step listdir start", flush=True)
    t0 = time.time()
    names = sorted(os.listdir(root))
    print("listdir", len(names), round(time.time() - t0, 2), "rssMB", rss_mb(), flush=True)
    files = [root / n for n in names if n.endswith(".safetensors")]
    print("safetensors", len(files), flush=True)
    for p in files[:max_files]:
        t = time.time()
        print("stat start", p.name, flush=True)
        st = p.stat()
        print("stat", p.name, st.st_size, round(time.time() - t, 2), "rssMB", rss_mb(), flush=True)
        t = time.time()
        fd = os.open(str(p), os.O_RDONLY)
        print("opened", p.name, flush=True)
        hdr = harness.parse_safetensors_header(fd)
        os.close(fd)
        print("header", p.name, hdr["header_len"], len(hdr["tensors"]), round(time.time() - t, 2), "rssMB", rss_mb(), flush=True)
    print("STEP_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
