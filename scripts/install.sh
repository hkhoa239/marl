#!/usr/bin/env bash
# Reproducible installation for the benchmark (tested 2026-12-01, Ubuntu 22.04, no sudo).
# Requirements on the host: git, uv (>=0.12), g++ (>=12), Boost >=1.74 dev libs, CUDA driver (optional).
# Exact package versions actually used are frozen in configs/requirements_{main,epymarl,mbd}_freeze.txt.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------- 1. papers + official repos
mkdir -p papers external third_party_src
declare -A P=( [2611.09644]=salt_separation_principle [2006.07869]=epymarl_benchmarking
  [2508.05890]=flow_based_task_assignment_lifelongta [2611.13382]=discrete_mbd
  [2609.15883]=optiflow_value_weighted_ot [2602.06138]=qdfm_flow_matching_offline_rl
  [2407.15595]=discrete_flow_matching [1705.10868]=token_passing_task_swaps )
for id in "${!P[@]}"; do
  [ -f "papers/${id}_${P[$id]}.pdf" ] || curl -sSL "https://arxiv.org/pdf/$id" -o "papers/${id}_${P[$id]}.pdf"
done
declare -A R=(
  [SALT]="lucia-pezzetti/SALT 09a4bd45cc7a5638d5fac17c986e53df5b500e3a"
  [task-assignment-robotic-warehouse]="uoe-agents/task-assignment-robotic-warehouse 6109c33f7228cace1e463c81f0568b754ff5f198"
  [epymarl]="uoe-agents/epymarl cbc38c09588064eab978501d0f12c2cf58fa7fc2"
  [LifelongTA]="YueZhang-studyuse/LifelongTA 5d6a5202f2f3e2d62242be9284d7d30dcf304b42"
  [discrete-mbd]="joonlee16/discrete-mbd 04898e78052afda49e739ee2c75a845575b55a86"
  [OptiFlow]="Yonsei-DILLab/OptiFlow d54ad7364646bed9405bf0b7fe313eea9587f3bf"
  [QDFM]="FairozNowerKhan/QDFM 35ebe68ce71ce01cc7dda270696fde9e6f326f0f"
  [fpo]="akanazawa/fpo 418c2554f7cd22d52e14c07d951280929d73bf2f" )
for d in "${!R[@]}"; do
  set -- ${R[$d]}
  [ -d "external/$d" ] || git clone -q "https://github.com/$1" "external/$d"
  git -C "external/$d" checkout -q "$2"
done
[ -d third_party_src/pyastar2d_TARWARE ] || git clone -q https://github.com/raulsteleac/pyastar2d_TARWARE third_party_src/pyastar2d_TARWARE
git -C third_party_src/pyastar2d_TARWARE checkout -q ff9257df2166e659f6c0a51bfc09b119db58d3d8

# MovingAI MAPF maps
mkdir -p datasets/maps/movingai
[ -f datasets/maps/movingai/mapf-map.zip ] || curl -sSL https://movingai.com/benchmarks/mapf/mapf-map.zip -o datasets/maps/movingai/mapf-map.zip
echo "9da2e4c5ce03aa4e063b3a283ce874590b36cc4f31a297fe7ecb00d105abf288  datasets/maps/movingai/mapf-map.zip" | sha256sum -c

# ---------------------------------------------------------------- 2. Python environments
mkdir -p envs
# main: our code, SALT, TA-RWARE, JAX (CPU/GPU), OR-Tools
[ -d envs/main ] || uv venv envs/main --python 3.12
UV="uv pip install --python envs/main/bin/python"
$UV "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
$UV numpy scipy pandas matplotlib "networkx==3.2.1" gymnasium pytest pyyaml tqdm "jax==0.11.0" "jaxlib==0.11.0" \
    seaborn tabulate psutil ortools setuptools wheel
# pyastar2d's legacy setup_requires breaks under build isolation -> build against the env's numpy
$UV --no-build-isolation ./third_party_src/pyastar2d_TARWARE
$UV --no-build-isolation -e external/task-assignment-robotic-warehouse

# epymarl: Python 3.10 (PyYAML==5.3.1 pin builds only with Cython<3; sacred needs pkg_resources -> setuptools<70)
[ -d envs/epymarl ] || uv venv envs/epymarl --python 3.10
UE="uv pip install --python envs/epymarl/bin/python"
$UE "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
$UE "setuptools<70" wheel "cython<3"
$UE --no-build-isolation "PyYAML==5.3.1"
$UE sacred numpy scipy gymnasium matplotlib seaborn tensorboard-logger pytest pandas "networkx==3.2.1" six==1.16.0 pyglet==1.5.11 imageio
$UE "git+https://github.com/uoe-agents/smaclite.git"   # imported unconditionally by epymarl/src/envs/__init__.py
$UE --no-build-isolation ./third_party_src/pyastar2d_TARWARE
$UE --no-build-isolation --no-deps -e external/task-assignment-robotic-warehouse

# mbd: the official lockfile, env kept outside the repo
UV_PROJECT_ENVIRONMENT="$ROOT/envs/mbd" uv sync --frozen --extra cuda12 --project external/discrete-mbd

# ---------------------------------------------------------------- 3. LifelongTA (C++)
# LEMON 1.3.1 (not packaged without sudo); its CMakeLists needs CMake < 4
[ -d envs/buildtools ] || uv venv envs/buildtools --python 3.12
uv pip install --python envs/buildtools/bin/python "cmake==3.27.9"
CMAKE="$ROOT/envs/buildtools/bin/cmake"
if [ ! -f third_party/lemon/share/lemon/cmake/LEMONConfig.cmake ]; then
  curl -sSL http://lemon.cs.elte.hu/pub/sources/lemon-1.3.1.tar.gz -o third_party_src/lemon-1.3.1.tar.gz
  echo "71b7c725f4c0b4a8ccb92eb87b208701586cf7a96156ebd821ca3ed855bad3c8  third_party_src/lemon-1.3.1.tar.gz" | sha256sum -c
  tar xzf third_party_src/lemon-1.3.1.tar.gz -C third_party_src
  mkdir -p third_party_src/lemon-1.3.1/build && cd third_party_src/lemon-1.3.1/build
  "$CMAKE" .. -DCMAKE_INSTALL_PREFIX="$ROOT/third_party/lemon" -DCMAKE_BUILD_TYPE=Release \
    -DLEMON_ENABLE_GLPK=NO -DLEMON_ENABLE_COIN=NO -DLEMON_ENABLE_ILOG=NO -DLEMON_ENABLE_SOPLEX=NO
  make -j6 lemon && make install
  cd "$ROOT"
fi
mkdir -p build/lifelongta && cd build/lifelongta
"$CMAKE" "$ROOT/external/LifelongTA" -DPYTHON=false -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROOT/third_party/lemon" -DLEMON_DIR="$ROOT/third_party/lemon/share/lemon/cmake"
make -j8
cd "$ROOT"

# ---------------------------------------------------------------- 4. datasets + tests
export PYTHONDONTWRITEBYTECODE=1
envs/main/bin/python scripts/generate_scenarios.py
envs/main/bin/python scripts/generate_trajectories.py --splits train,val --policies random,greedy,hungarian
JAX_PLATFORMS=cpu envs/main/bin/python -m pytest -q -p no:cacheprovider tests/
echo "install OK"
