#!/usr/bin/env python
"""Run the *official* SALT grid-world driver through the compatibility shim.

Usage: identical to external/SALT/gridworld/scripts/run_comparison.py, but
``--p`` must be a single value (the official multi-p path re-launches the
script in a subprocess, which would bypass the shim).

    PYTHONPATH=external/SALT/gridworld:. python scripts/run_salt_official.py \
        --noise_mode individual --p 0.1 --sep_method q --outdir results/raw/salt/x
"""
from __future__ import annotations

import json
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALT_DIR = os.path.join(ROOT, "external", "SALT", "gridworld")
for p in (SALT_DIR, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.baselines.salt_adapter import compat  # noqa: E402


def main() -> None:
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == "--p" and "," in argv[i + 1]:
            raise SystemExit("run_salt_official.py: pass a single --p value per call")
        if tok.startswith("--p=") and "," in tok:
            raise SystemExit("run_salt_official.py: pass a single --p value per call")
    compat.apply()
    script = os.path.join(SALT_DIR, "scripts", "run_comparison.py")
    sys.argv = [script] + argv
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        print("[salt-compat] shimmed kwargs:", json.dumps(compat.PATCH_LOG))


if __name__ == "__main__":
    main()
