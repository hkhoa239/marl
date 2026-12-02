#!/usr/bin/env python
"""Launch the *official* EPyMARL trainer with extra env registrations.

Replicates the ``__main__`` block of external/epymarl/src/main.py, except:
  * registers ``tarware`` and ``mapd`` envs (src/baselines/epymarl_adapter);
  * sacred results go to results/raw/epymarl/sacred (not inside external/).

Usage (same CLI as EPyMARL):
  python scripts/run_epymarl.py --config=mappo --env-config=gymma with \
      env=tarware env_args.key=tarware-tiny-3agvs-2pickers-partialobs-v1 ...
"""
from __future__ import annotations

import os
import sys
from copy import deepcopy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPY = os.path.join(ROOT, "external", "epymarl", "src")
sys.path.insert(0, EPY)
sys.path.insert(1, ROOT)

import yaml  # noqa: E402
import torch as th  # noqa: E402

import main as epy_main  # noqa: E402  (EPyMARL's src/main.py; defines `ex`)
from envs import REGISTRY  # noqa: E402
from sacred.observers import FileStorageObserver  # noqa: E402

from src.baselines.epymarl_adapter.envs import TarwareEnv, MAPDEnv  # noqa: E402


def _tarware(**kw):
    kw.pop("pretrained_wrapper", None)
    return TarwareEnv(**kw)


def _mapd(**kw):
    kw.pop("pretrained_wrapper", None)
    kw.pop("key", None)
    return MAPDEnv(**kw)


REGISTRY["tarware"] = _tarware
REGISTRY["mapd"] = _mapd

RESULTS = os.path.join(ROOT, "results", "raw", "epymarl")

if __name__ == "__main__":
    params = deepcopy(sys.argv)
    th.set_num_threads(1)
    with open(os.path.join(EPY, "config", "default.yaml")) as f:
        config_dict = yaml.load(f, Loader=yaml.FullLoader)
    env_config = epy_main._get_config(params, "--env-config", "envs")
    alg_config = epy_main._get_config(params, "--config", "algs")
    config_dict = epy_main.recursive_dict_update(config_dict, env_config)
    config_dict = epy_main.recursive_dict_update(config_dict, alg_config)
    config_dict["local_results_path"] = RESULTS
    # declare env_args used by our adapters (sacred rejects undeclared CLI keys)
    for k, v in {"scenario_split": "train", "max_tasks": 8, "n_max": 8, "eval_mode": False,
                 "limit": None}.items():
        config_dict["env_args"].setdefault(k, v)
    map_name = config_dict["env_args"].get("key") or "env"
    for p in params:
        if p.startswith("env_args.key"):
            map_name = p.split("=")[1]
        if p.startswith("env_args.scenario_split"):
            map_name = "mapd_" + p.split("=")[1]
    epy_main.ex.add_config(config_dict)
    epy_main.ex.observers.append(
        FileStorageObserver.create(os.path.join(RESULTS, "sacred", config_dict["name"], map_name)))
    epy_main.ex.run_commandline(params)
