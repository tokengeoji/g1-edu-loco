#!/usr/bin/env bash
# Author: Codex (IIC)
# Standalone, simulation-only workspace for the historical A6000 experiment.
set -eu -o pipefail
[[ ${ACCEPT_EULA:-} == Y ]] || exit 2
docker run -it --name g1-local-stair --pull=never --platform linux/amd64 \
  --gpus device=0 -e NVIDIA_VISIBLE_DEVICES=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility -e ACCEPT_EULA=Y \
  --ipc=private --shm-size=2g --network bridge --security-opt=no-new-privileges:true \
  --label org.iic.purpose=g1-stair-sim --workdir /workspace --entrypoint /bin/bash \
  nvcr.io/nvidia/isaac-lab:2.3.0 -ec '
    if [[ ! -d g1-edu-loco/.git ]]; then
      git clone --depth=1 --single-branch --branch dev https://github.com/tokengeoji/g1-edu-loco.git g1-edu-loco
    fi
    exec bash g1-edu-loco/simulation/isaaclab/open_workspace.sh'
