"""Aggregation helpers: load per-episode JSONL results, produce CSV / Markdown tables."""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAIN_METRICS = [
    ("completion_rate", "Completion↑", 3), ("throughput", "Throughput↑", 4),
    ("avg_flow_time", "FlowTime↓", 1), ("deadline_miss_rate", "Miss↓", 3), ("return", "Return↑", 1),
    ("conflict_rate", "Conflict↓", 4), ("stuck_frac", "Stuck↓", 4), ("deadlock", "DeadlockEp↓", 3),
    ("switch_rate", "Switch↓", 2), ("feasible_assignment_rate", "Feasible↑", 3),
    ("latency_mean_ms", "Lat(ms)↓", 2), ("latency_p95_ms", "P95(ms)↓", 1),
]


def load_jsonl(paths: Iterable[str]) -> pd.DataFrame:
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(l) for l in f]
    return pd.DataFrame(rows)


def load_exp(exp: str, split: str) -> pd.DataFrame:
    return load_jsonl(sorted(glob.glob(os.path.join(ROOT, "results", "raw", "mapd", exp, split, "*.jsonl"))))


def summary(df: pd.DataFrame, by: List[str], metrics=MAIN_METRICS, common_only: bool = True) -> pd.DataFrame:
    """mean, std, 95% CI half-width per group; restrict to scenarios evaluated by all policies."""
    if common_only and "scenario_id" in df and "policy" in df:
        counts = df.groupby("scenario_id")["policy"].nunique()
        full = counts[counts == df["policy"].nunique()].index
        df = df[df["scenario_id"].isin(full)]
    out = []
    for key, g in df.groupby(by):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row["n"] = len(g)
        for m, _, _ in metrics:
            if m in g:
                v = g[m].astype(float).dropna()
                row[m] = v.mean()
                row[m + "_std"] = v.std(ddof=1) if len(v) > 1 else 0.0
                row[m + "_ci"] = 1.96 * row[m + "_std"] / np.sqrt(max(len(v), 1))
        out.append(row)
    return pd.DataFrame(out)


def paired_delta(df: pd.DataFrame, ref: str, metric: str) -> pd.DataFrame:
    """Per-policy mean paired difference vs reference policy on common scenarios (+95% CI)."""
    piv = df.pivot_table(index="scenario_id", columns="policy", values=metric)
    piv = piv.dropna()
    rows = []
    for p in piv.columns:
        d = piv[p] - piv[ref]
        rows.append({"policy": p, f"d_{metric}": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                     "win_rate": float((d > 0).mean()), "n": len(d)})
    return pd.DataFrame(rows)


def to_markdown(s: pd.DataFrame, by: List[str], metrics=MAIN_METRICS, std: bool = True) -> str:
    cols = by + ["n"] + [lab for m, lab, _ in metrics if m in s]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in s.iterrows():
        cells = [str(r[b]) for b in by] + [str(int(r["n"]))]
        for m, lab, prec in metrics:
            if m not in s:
                continue
            if std:
                cells.append(f"{r[m]:.{prec}f} ± {r[m + '_std']:.{prec}f}")
            else:
                cells.append(f"{r[m]:.{prec}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(s: pd.DataFrame, name: str, by: List[str], metrics=MAIN_METRICS, std: bool = True, title: str = ""):
    d = os.path.join(ROOT, "results", "tables")
    os.makedirs(d, exist_ok=True)
    s.to_csv(os.path.join(d, name + ".csv"), index=False)
    md = (f"### {title}\n\n" if title else "") + to_markdown(s, by, metrics, std) + "\n"
    with open(os.path.join(d, name + ".md"), "w") as f:
        f.write(md)
    return md
