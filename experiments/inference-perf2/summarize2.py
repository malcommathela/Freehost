import json
import statistics
import sys
from collections import defaultdict


def stats(values):
    clean = [v for v in values if isinstance(v, (int, float))]
    if not clean:
        return {"n": 0}
    return {
        "n": len(clean),
        "median": round(statistics.median(clean), 3),
        "mean": round(statistics.mean(clean), 3),
        "stdev": round(statistics.stdev(clean), 3) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
        "values": clean,
    }


def pct(baseline, optimized):
    if not baseline or optimized is None:
        return None
    return round((optimized - baseline) / baseline * 100, 1)


def scenario_key(label):
    head, _, tail = label.rpartition("-")
    return head if tail.isdigit() else label


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results2.json"
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    grouped = defaultdict(lambda: defaultdict(list))
    loads = defaultdict(list)
    rsss = defaultdict(list)
    vrams = defaultdict(list)
    hashes = defaultdict(set)
    ablations = defaultdict(list)
    for run in data.get("runs", []):
        variant = run.get("variant")
        phase = run.get("phase")
        state = run.get("state") or {}
        loads[(variant, phase)].append(state.get("model_load_s"))
        rsss[(variant, phase)].append(run.get("peak_rss_bytes"))
        vrams[(variant, phase)].append(run.get("vram_peak_bytes"))
        for gen in run.get("generations") or []:
            label = gen.get("label") or ""
            if label.startswith("warmup"):
                continue
            key = scenario_key(label)
            grouped[(variant, phase)][key].append(gen)
            hashes[(phase, key)].add(gen.get("text_sha"))
        for gen in run.get("ablations") or []:
            label = (gen.get("label") or "").rsplit("-", 1)[0]
            ablations[label].append(gen.get("decode_tokens_per_s"))
    out = {"loads": {}, "rss": {}, "vram": {}, "scenarios": {}, "hash_equal": {}, "ablations": {}}
    for cell in sorted(loads):
        name = f"{cell[0]}:{cell[1]}"
        out["loads"][name] = stats(loads[cell])
        out["rss"][name] = stats(rsss[cell])
        out["vram"][name] = stats(vrams[cell])
    scenario_names = set()
    for cell_groups in grouped.values():
        scenario_names.update(cell_groups)
    for phase in ("warm", "cold"):
        for name in sorted(scenario_names):
            entry = {}
            medians = {}
            for variant in ("baseline", "optimized"):
                gens = grouped.get((variant, phase), {}).get(name, [])
                if not gens:
                    continue
                entry[variant] = {
                    "ttft_ms": stats([g.get("ttft_ms") for g in gens]),
                    "decode_tokens_per_s": stats([g.get("decode_tokens_per_s") for g in gens]),
                    "elapsed_s": stats([g.get("elapsed_s") for g in gens]),
                    "cached_prompt_tokens": stats([g.get("cached_prompt_tokens") for g in gens]),
                }
                medians[variant] = entry[variant]
            if "baseline" in medians and "optimized" in medians:
                entry["delta_pct"] = {
                    "ttft_ms": pct(medians["baseline"]["ttft_ms"].get("median"), medians["optimized"]["ttft_ms"].get("median")),
                    "decode_tokens_per_s": pct(
                        medians["baseline"]["decode_tokens_per_s"].get("median"),
                        medians["optimized"]["decode_tokens_per_s"].get("median"),
                    ),
                }
            out["scenarios"][f"{phase}:{name}"] = entry
            out["hash_equal"][f"{phase}:{name}"] = len(hashes.get((phase, name), set())) <= 2
    for label in sorted(ablations):
        out["ablations"][label] = stats(ablations[label])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
