#!/usr/bin/env bash
set -euo pipefail
incident=/workspace/runs/isaac-g1-official-stair-ft-v1/health-incidents/0fcc64f148bc88206a9f
output="$incident/investigation/precision/compact-panel"
bootstrap=/workspace/runs/isaac-g1-official-stair-ft-v1-material-v2/training/material-parent.pt
digest=2bc813365c80c228294d1d16eae10284886c39da77021e4d19f83118fe71f6f8
export G1_STAIR_SAFE_FINISH=1 G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1
export G1_STAIR_LANE_LAYOUT=compact-yz-v1 G1_STAIR_SLIP_ESTIMATOR=material-displacement-v2
export G1_STAIR_MATERIAL_PHASE=1 PYTHONPATH=.
exec /isaac-sim/python.sh -u -m simulation.isaaclab.stair_entry_evaluation \
  --arm random-speed-entry-v3 --lane-layout compact-yz-v1 --checkpoint "$bootstrap" \
  --sha256 "$digest" --update 285 --seed 31001 --rollout 0 --output "$output"
