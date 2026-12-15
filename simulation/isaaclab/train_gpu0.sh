#!/usr/bin/env bash
# Author: Codex
# Start only on explicit invocation in the GPU 0 training container.
set -euo pipefail
cd /workspace/g1-edu-loco
source simulation/isaaclab/workspace_gpu.sh
export PYTHONPATH="/workspace/ort-lib:${PYTHONPATH:-}"
exec /isaac-sim/python.sh -u -m simulation.isaaclab.stair_sequential_train \
    --ppo50-init "$@"
