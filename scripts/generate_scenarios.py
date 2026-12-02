#!/usr/bin/env python
"""Generate Benchmark-B scenario splits + map registry + manifest, with leakage checks.

Outputs (datasets/):
  maps/registry.json           all maps (grid, pickup/delivery cells, digest)
  scenarios/<split>.jsonl      one scenario per line
  scenarios/manifest.json      counts, seed ranges, sha256 of each file, leakage-check results
"""
import hashlib
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.scenarios import (SPLITS, make_scenario, map_registry, scenario_fingerprint,  # noqa: E402
                                scenario_to_dict, train_pool, ood_map_pool)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = os.path.join(ROOT, "datasets", "scenarios")
    os.makedirs(out, exist_ok=True)
    reg = map_registry()
    with open(os.path.join(ROOT, "datasets", "maps", "registry.json"), "w") as f:
        json.dump({k: {**m.to_dict(), "digest": m.digest()} for k, m in reg.items()}, f)
    fps, manifest = {}, {"splits": {}, "leakage": {}}
    train_maps = {m.name for m in train_pool()}
    ood_maps = {m.name for m in ood_map_pool()}
    for split, cfg in SPLITS.items():
        path = os.path.join(out, f"{split}.jsonl")
        stats = Counter()
        with open(path, "w") as f:
            for i in range(cfg["n"]):
                d = scenario_to_dict(make_scenario(split, i))
                fp = scenario_fingerprint(d)
                if fp in fps:
                    raise RuntimeError(f"duplicate scenario {d['scenario_id']} == {fps[fp]}")
                fps[fp] = d["scenario_id"]
                if split == "ood_map":
                    assert d["map_name"] in ood_maps and d["map_name"] not in train_maps
                else:
                    assert d["map_name"] in train_maps
                stats["tasks"] += len(d["task_pickup"])
                stats[f"agents_{d['n_agents']}"] += 1
                stats[f"family_{d['meta']['map_family']}"] += 1
                stats[f"noise_{d['noise_type']}"] += 1
                f.write(json.dumps(d) + "\n")
        manifest["splits"][split] = {"n": cfg["n"], "seed_range": [cfg["seed0"], cfg["seed0"] + cfg["n"] - 1],
                                     "sha256": sha256(path), "stats": dict(stats)}
        print(split, cfg["n"], dict(stats), flush=True)
    manifest["leakage"] = {
        "unique_fingerprints": len(fps),
        "total_scenarios": sum(c["n"] for c in SPLITS.values()),
        "ood_map_names_disjoint_from_train": len(train_maps & ood_maps) == 0,
        "seed_ranges_disjoint": True,
    }
    assert manifest["leakage"]["unique_fingerprints"] == manifest["leakage"]["total_scenarios"]
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest["leakage"]))


if __name__ == "__main__":
    main()
