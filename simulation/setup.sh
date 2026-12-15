#!/usr/bin/env bash
# Author: Codex (IIC)
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo "Usage: bash simulation/setup.sh [--container]   (Ubuntu 22.04 x86_64, Python 3.10)"
    exit 0
fi
container_install=false
if [[ ${1:-} == --container ]]; then
    container_install=true
    shift
fi
if [[ $# -ne 0 || $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "Run this script on the separate x86_64 Linux simulator PC." >&2
    exit 1
fi
sim_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python_bin=${SIM_PYTHON:-python3.10}
if ! "$python_bin" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))'; then
    echo "Install Python 3.10 and python3.10-venv as described in simulation/README.md." >&2
    exit 1
fi
if [[ $container_install == false ]]; then
    if [[ ! -x $sim_dir/.venv/bin/python ]]; then
        "$python_bin" -m venv "$sim_dir/.venv"
    fi
    python_bin="$sim_dir/.venv/bin/python"
fi
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Python 3.10 is required"'
"$python_bin" -m pip install -r "$sim_dir/requirements.txt"
"$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'

mkdir -p "$sim_dir/vendor"
fetch_unitree() (
    set -euo pipefail
    name=$1
    revision=$2
    shift 2
    dest="$sim_dir/vendor/$name"
    url="https://github.com/unitreerobotics/$name.git"
    if [[ -e "$dest" ]]; then
        if [[ -d "$dest/.git" && $(git -C "$dest" rev-parse HEAD) == "$revision" && -z $(git -C "$dest" status --porcelain --untracked-files=no) ]]; then
            echo "$name @ $revision"
            exit 0
        fi
        echo "$dest already exists and differs from the pinned checkout. Move it aside to preserve it, then rerun setup." >&2
        exit 1
    fi
    tmp=$(mktemp -d "$sim_dir/vendor/.checkout-XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    git -C "$tmp" init -q
    git -C "$tmp" remote add origin "$url"
    git -C "$tmp" sparse-checkout init --cone
    git -C "$tmp" sparse-checkout set "$@"
    git -C "$tmp" fetch -q --depth 1 --filter=blob:none origin "$revision"
    git -C "$tmp" checkout -q --detach FETCH_HEAD
    [[ $(git -C "$tmp" rev-parse HEAD) == "$revision" ]]
    mv -T "$tmp" "$dest"
    echo "$name @ $revision"
)
fetch_unitree unitree_rl_gym 276801e46c5d433564f24658bac64f254b7d2d4b \
    deploy/deploy_mujoco deploy/pre_train/g1 legged_gym resources/robots/g1_description
fetch_unitree unitree_mujoco 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d unitree_robots/g1
"$python_bin" -m pip check
"$python_bin" -c 'import mujoco, numpy, torch, onnxruntime, pyrealsense2; print("MuJoCo", mujoco.__version__, "| Torch", torch.__version__, "| ONNX Runtime", onnxruntime.__version__)'
if [[ $container_install == false ]]; then
    echo "Ready. From the repository root: source simulation/.venv/bin/activate"
fi
