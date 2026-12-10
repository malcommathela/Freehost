import importlib.util
import json
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "experiments" / "issue14-colibri" / "harness.py"
SPEC = importlib.util.spec_from_file_location("issue14_harness", HARNESS)
h = importlib.util.module_from_spec(SPEC)
sys.modules["issue14_harness"] = h
SPEC.loader.exec_module(h)


def test_bounded_cache_cap_and_eviction(tmp_path):
    source = h.DeterministicSource(64 * 1024 * 1024)
    cache = h.BoundedChunkCache(tmp_path / "c", 8 * 1024 * 1024, source, chunk_bytes=1024 * 1024)
    for off in (0, 2 * 1024 * 1024, 4 * 1024 * 1024, 6 * 1024 * 1024, 8 * 1024 * 1024, 12 * 1024 * 1024, 16 * 1024 * 1024, 20 * 1024 * 1024, 24 * 1024 * 1024, 28 * 1024 * 1024):
        cache.read_range(off, 1024 * 1024)
    stats = cache.stats()
    assert stats["current_bytes"] <= stats["cap_bytes"]
    assert stats["high_water_bytes"] <= stats["cap_bytes"]
    assert stats["evictions"] >= 1
    assert stats["within_cap"]


def test_cache_cap_rejects_oversized_chunk(tmp_path):
    source = h.DeterministicSource(64 * 1024 * 1024)
    cache = h.BoundedChunkCache(tmp_path / "c", 1024, source, chunk_bytes=2048)
    with pytest.raises(h.CacheCapExceeded):
        cache.read_range(0, 16)


def test_integrity_identical_after_eviction_and_remount(tmp_path):
    source = h.DeterministicSource(32 * 1024 * 1024, seed=b"integrity")
    cache = h.BoundedChunkCache(tmp_path / "c", 2 * 1024 * 1024, source, chunk_bytes=1024 * 1024)
    first = cache.read_range(3 * 1024 * 1024 + 17, 12345)
    cache.read_range(0, 1024 * 1024)
    cache.read_range(1024 * 1024, 1024 * 1024)
    cache.read_range(2 * 1024 * 1024, 1024 * 1024)
    second = cache.read_range(3 * 1024 * 1024 + 17, 12345)
    expected = source.fetch(3 * 1024 * 1024 + 17, 12345)
    assert first == expected == second


def test_corruption_detected_and_refetched(tmp_path):
    source = h.DeterministicSource(8 * 1024 * 1024)
    cache = h.BoundedChunkCache(tmp_path / "c", 4 * 1024 * 1024, source, chunk_bytes=1024 * 1024)
    cache.read_range(0, 100)
    chunk = tmp_path / "c" / "chunk-000000000000.bin"
    chunk.write_bytes(b"x" * chunk.stat().st_size)
    data = cache.read_range(0, 100)
    assert data == source.fetch(0, 100)
    assert cache.corruptions >= 1


def test_disk_guard_aborts_when_reserve_would_break(tmp_path):
    with pytest.raises(h.DiskReserveViolation):
        h.check_disk_guard(tmp_path, reserve_bytes=10**18, cache_cap_bytes=10**12)


def test_redaction_removes_tokens():
    text = "HF_TOKEN=hf_abcdef1234567890abcdef authorization: Bearer abc123 token=xyz123"
    out = h.redact(text)
    assert "hf_abcdef" not in out
    assert "abc123" not in out
    assert "xyz123" not in out
    assert "redacted" in out


def test_percentile_and_decision_thresholds():
    assert h.percentile([1, 2, 3, 4], 50) == 2
    good = [{"decode_tokens_per_s": 6.0, "ttft_s": 5.0}] * 3
    assert h.decide(good, True, True, True) == "GO"
    slow = [{"decode_tokens_per_s": 0.05, "ttft_s": 120.0}] * 3
    assert h.decide(slow, True, True, True) == "NO-GO"
    assert "insufficient" in h.decide(good[:1], True, True, True)
    assert h.decide(good, False, True, True) == "NO-GO"


def test_synthetic_trace_repeatable(tmp_path):
    res = h.synthetic_run(16 * 1024 * 1024, 0, 1, 7, tmp_path, virtual_size=64 * 1024 * 1024, chunk_bytes=1024 * 1024)
    run = res["runs"][0]
    assert run["hashes_ok"]
    assert run["cache"]["within_cap"]
    assert run["reads"] > 0


def test_probe_helpers_parse_header(tmp_path):
    p = tmp_path / "out-00000.safetensors"
    header = json.dumps({"__metadata__": {}, "a.weight": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}, "model.layers.0.experts.0.gate_proj.weight": {"dtype": "U8", "shape": [8], "data_offsets": [4, 12]}}).encode()
    p.write_bytes(len(header).to_bytes(8, "little") + header + b"0123456789AB")
    import os
    fd = os.open(str(p), os.O_RDONLY)
    try:
        parsed = h.parse_safetensors_header(fd)
    finally:
        os.close(fd)
    assert parsed["data_start"] == 8 + len(header)
    assert "a.weight" in parsed["tensors"]
