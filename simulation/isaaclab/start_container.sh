#!/usr/bin/env bash
# Author: Codex (IIC)
# Execute on the client PC. Sends Docker API requests via SSH to the training server.
set -eu -o pipefail
if [[ $# != 1 || $1 != ssh://* || ${ACCEPT_EULA:-} != Y ]]; then
    echo 'Usage after accepting the NVIDIA image license: ACCEPT_EULA=Y bash start_container.sh ssh://user@training-server' >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
rev=$(git -C "$root" rev-parse HEAD)
remote=(docker --host "$1")
image=nvcr.io/nvidia/isaac-lab:2.3.0@sha256:f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20
name=jsj-g1-stair-a6000-1
if "${remote[@]}" container inspect "$name" >/dev/null 2>&1; then
    echo "Container $name already exists. Inspect or resume the existing container." >&2
    exit 2
fi
"${remote[@]}" pull --platform linux/amd64 "$image"
if [[ $("${remote[@]}" image inspect --format '{{len .Config.Volumes}}' "$image") != 0 ]]; then
    echo 'Unexpected automatic volumes declared by image' >&2
    exit 2
fi
identity=$("${remote[@]}" run --rm --gpus device=1 -e NVIDIA_VISIBLE_DEVICES=1 \
    --network none --entrypoint nvidia-smi "$image" --query-gpu=uuid,name --format=csv,noheader)
if [[ ! $identity =~ ^(GPU-[0-9a-fA-F-]{36}),[[:space:]]*NVIDIA[[:space:]]RTX[[:space:]]A6000$ ]]; then
    echo "Expected exactly one RTX A6000 at host index 1, got: $identity" >&2
    exit 2
fi
uuid=${BASH_REMATCH[1]}
"${remote[@]}" create --platform linux/amd64 --name "$name" \
    --gpus "device=$uuid" -e "NVIDIA_VISIBLE_DEVICES=$uuid" -e "G1_EXPECTED_GPU_UUID=$uuid" \
    -e "G1_SOURCE_COMMIT=$rev" -e ACCEPT_EULA=Y --shm-size=2g --network bridge \
    --label org.iic.purpose=g1-stair-sim --entrypoint /usr/bin/sleep "$image" infinity
if [[ $("${remote[@]}" inspect --format '{{len .Mounts}}' "$name") != 0 ]]; then
    echo "Unexpected mount in new container $name; inspect the stopped container" >&2
    exit 2
fi
"${remote[@]}" start "$name"
"${remote[@]}" exec "$name" bash -euc '
    git init --quiet /workspace/g1-edu-loco
    git -C /workspace/g1-edu-loco fetch --depth=1 https://github.com/tokengeoji/g1-edu-loco.git "$G1_SOURCE_COMMIT"
    git -C /workspace/g1-edu-loco checkout --quiet --detach "$G1_SOURCE_COMMIT"
    bash /workspace/g1-edu-loco/simulation/isaaclab/prepare.sh
'
echo "Prepared $name using $uuid (host index 1), project commit $rev"
