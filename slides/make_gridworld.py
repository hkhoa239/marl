#!/usr/bin/env python
"""TikZ drawing of the gridworld example for slide 1 (the paper's Figure-1 instance, bottleneck map).

Two agents, two pickup-and-delivery tasks. Distance-based (OT/Hungarian) assignment sends both agents
through the single doorway in opposite directions at about the same time (head-on conflict).
Writes slides/gridworld.tex.  Run from the repo root:  envs/main/bin/python slides/make_gridworld.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.scenarios import map_registry  # noqa: E402
from src.planning.paths import PathCache  # noqa: E402

ex = json.load(open(os.path.join(ROOT, "reports/icml/figures/example_instance.json")))
c = ex["candidates"][ex["fig_idx"]]
M = map_registry()[ex["map"]]
pc = PathCache(M)
H, W = M.grid.shape
S = 0.34  # cell size (cm)


def xy(rc, off=(0.0, 0.0)):
    r, col = int(rc[0]), int(rc[1])
    return (col + 0.5 + off[0]) * S, (H - 1 - r + 0.5 + off[1]) * S


def path_cells(a, b):
    return [M.cell_rc[x] for x in pc.get(int(a), int(b))]


out = [r"\begin{tikzpicture}[line cap=round, line join=round]"]
# background and grid
out.append(rf"\fill[gridbg] (0,0) rectangle ({W * S:.3f},{H * S:.3f});")
out.append(rf"\draw[gridline, step={S}cm] (0,0) grid ({W * S:.3f},{H * S:.3f});")
# obstacles
for r, col in np.argwhere(M.grid == 1):
    x0, y0 = col * S, (H - 1 - r) * S
    out.append(rf"\fill[obst] ({x0:.3f},{y0:.3f}) rectangle ({x0 + S:.3f},{y0 + S:.3f});")
out.append(rf"\draw[gridframe] (0,0) rectangle ({W * S:.3f},{H * S:.3f});")
# doorway highlight (the only opening of the wall in column 8)
door = (14, 8)
x0, y0 = door[1] * S, (H - 1 - door[0]) * S
out.append(rf"\fill[doorfill] ({x0:.3f},{y0:.3f}) rectangle ({x0 + S:.3f},{y0 + S:.3f});")

cols = ["agentA", "agentB"]
offs = [(-0.13, 0.13), (0.13, -0.13)]
y = c["y_sp0"]   # distance-based (travel-time) assignment
for i in range(2):
    j = y[i]
    e = path_cells(c["pos"][i], c["pk"][j])
    l = path_cells(c["pk"][j], c["dl"][j])
    for cells, style in ((e, "emptyleg"), (l, "loadedleg")):
        pts = " -- ".join("({:.3f},{:.3f})".format(*xy(rc, offs[i])) for rc in cells)
        out.append(rf"\draw[{style}, {cols[i]}, -{{Stealth[length=1.6mm]}}] {pts};")
# markers
for i in range(2):
    j = y[i]
    ax, ay = xy(M.cell_rc[c["pos"][i]])
    px, py = xy(M.cell_rc[c["pk"][j]])
    dx, dy = xy(M.cell_rc[c["dl"][j]])
    out.append(rf"\node[agentnode, fill={cols[i]}] at ({ax:.3f},{ay:.3f}) {{\tiny\textbf{{{i + 1}}}}};")
    out.append(rf"\node[pickupnode, draw={cols[i]}] at ({px:.3f},{py:.3f}) {{\tiny\textbf{{{i + 1}}}}};")
    out.append(rf"\node[deliverynode, draw={cols[i]}] at ({dx:.3f},{dy:.3f}) {{}};")
    out.append(rf"\node[font=\tiny\bfseries, text={cols[i]}] at ({dx:.3f},{dy - 0.02:.3f}) {{{i + 1}}};")
# head-on marker at the doorway
cx, cy = xy(door)
out.append(rf"\node[conflict] (hc) at ({cx:.3f},{cy:.3f}) {{}};")
out.append(r"\node[conflictlabel, anchor=north] at (" + f"{cx:.3f},{-0.12:.3f}" + r") {head-on at the door, $t\approx8$};")
out.append(r"\end{tikzpicture}")
open(os.path.join(ROOT, "slides", "gridworld.tex"), "w").write("\n".join(out) + "\n")
meta = dict(T_hung=min(c["T"]), T_other=max(c["T"]), real_hung=c["real_sp0"][0], real_csdt=c["real_sp"][0])
json.dump(meta, open(os.path.join(ROOT, "slides", "gridworld_numbers.json"), "w"), indent=1)
print("wrote slides/gridworld.tex", meta)
