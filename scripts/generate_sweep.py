#!/usr/bin/env python
"""Write the Exp-3b congestion / arrival sweep as a scenario split (datasets/scenarios/sweep.jsonl).

Grid: maps {open-16-tr0, warehouse-16-tr0, bottleneck-16-tr0, room-32-32-4}
      x agents {4, 8, 16, 24} x load {0.5, 1.0, 1.5} x noise p {0, 0.1, 0.2} (independent)
      x 6 repetitions.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.scenarios import make_sweep_scenario, scenario_to_dict  # noqa: E402

MAPS = ["open-16-tr0", "warehouse-16-tr0", "bottleneck-16-tr0", "room-32-32-4"]
rows = []
for mp in MAPS:
    for n in (4, 8, 16, 24):
        for load in (0.5, 1.0, 1.5):
            for p in (0.0, 0.1, 0.2):
                for r in range(6):
                    sc = make_sweep_scenario(mp, n, load, p, r)
                    d = scenario_to_dict(sc)
                    rows.append(d)
# re-index ids so that run_mapd_eval's '<split>-<idx:05d>' bookkeeping works
with open(os.path.join(ROOT, "datasets", "scenarios", "sweep.jsonl"), "w") as f:
    for i, d in enumerate(rows):
        d["meta"]["sweep_id"] = d["scenario_id"]
        d["scenario_id"] = f"sweep-{i:05d}"
        f.write(json.dumps(d) + "\n")
print(len(rows), "sweep scenarios")
