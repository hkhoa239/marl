#!/usr/bin/env python
"""Dynamic validation scenarios for method design (datasets/scenarios/val_dyn.jsonl).

Seeds: make_sweep_scenario with repetition index >= 100, i.e. disjoint from the sweep test reps 0-5
and from all split seed ranges.  Two regimes (the method's target regimes):
  overload   maps {open-16-tr0, warehouse-16-tr0, bottleneck-16-tr0, dynamic-16-tr1} x n {6, 8}
             x load {1.0, 1.5} x (p, type) {(0, none), (0.1, independent), (0.1, correlated)} x 2 reps
  dense      warehouse-16-tr0 x n {16, 24} x load {0.5, 1.0, 1.5} x p {0, 0.1, 0.2} x 2 reps
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.scenarios import make_sweep_scenario, scenario_to_dict  # noqa: E402

rows = []
for mp in ["open-16-tr0", "warehouse-16-tr0", "bottleneck-16-tr0", "dynamic-16-tr1"]:
    for n in (6, 8):
        for load in (1.0, 1.5):
            for p, nt in ((0.0, "independent"), (0.1, "independent"), (0.1, "correlated")):
                for r in (100, 101):
                    d = scenario_to_dict(make_sweep_scenario(mp, n, load, p, r, noise_type=nt))
                    d["meta"]["regime"] = "overload"
                    rows.append(d)
for n in (16, 24):
    for load in (0.5, 1.0, 1.5):
        for p in (0.0, 0.1, 0.2):
            for r in (100, 101):
                d = scenario_to_dict(make_sweep_scenario("warehouse-16-tr0", n, load, p, r))
                d["meta"]["regime"] = "dense_warehouse"
                rows.append(d)
with open(os.path.join(ROOT, "datasets", "scenarios", "val_dyn.jsonl"), "w") as f:
    for i, d in enumerate(rows):
        d["meta"]["sweep_id"] = d["scenario_id"]
        d["scenario_id"] = f"val_dyn-{i:05d}"
        d["split"] = "val_dyn"
        f.write(json.dumps(d) + "\n")
print(len(rows), "val_dyn scenarios")
