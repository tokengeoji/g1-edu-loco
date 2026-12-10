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
cuda_image=nvidia/cuda:12.8.1-base-ubuntu22.04
base=nvcr.io/nvidia/isaac-lab:2.3.0@sha256:f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20
image=jsj-g1-isaaclab:2.3.0
name=jsj-g1-stair-a6000-1
if "${remote[@]}" container inspect "$name" >/dev/null 2>&1; then
    echo "Container $name already exists. Inspect or resume the existing container." >&2
    exit 2
fi
if [[ $("${remote[@]}" image inspect --format '{{len .Config.Volumes}}' "$cuda_image") != 0 ]]; then
    echo "Expected the preinstalled CUDA probe image with no automatic volumes: $cuda_image" >&2
    exit 2
fi
identity=$("${remote[@]}" run --rm --name jsj-g1-stair-gpu1-probe --pull=never --gpus device=1 \
    -e NVIDIA_VISIBLE_DEVICES=1 -e NVIDIA_DRIVER_CAPABILITIES=utility \
    --network none --security-opt=no-new-privileges:true --entrypoint nvidia-smi "$cuda_image" \
    --query-gpu=uuid,name,pci.bus_id --format=csv,noheader)
uuid_re='GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}'
if [[ $identity == *$'\n'* || ! $identity =~ ^($uuid_re),[[:blank:]]*NVIDIA\ RTX\ A6000,[[:blank:]]*00000000:67:00\.0$ ]]; then
    echo "Expected one RTX A6000 at host index 1, PCI 00000000:67:00.0. Received: $identity" >&2
    exit 2
fi
uuid=${BASH_REMATCH[1]}
if ! "${remote[@]}" image inspect "$image" >/dev/null 2>&1; then
    builder=$("${remote[@]}" buildx inspect default)
    if ! grep -Eq '^Driver:[[:blank:]]+docker[[:blank:]]*$' <<< "$builder"; then
        echo 'Expected the remote Docker Engine built-in builder' >&2
        exit 2
    fi
    printf 'FROM %s\nLABEL org.opencontainers.image.base.name="%s"\n' "$base" "$base" | \
        "${remote[@]}" buildx build --builder default --platform linux/amd64 --provenance=false --tag "$image" -
fi
if [[ $("${remote[@]}" image inspect --format '{{index .Config.Labels "org.opencontainers.image.base.name"}}' "$image") != "$base" ]]; then
    echo "Image tag $image has unexpected base provenance; inspect the existing image" >&2
    exit 2
fi
if [[ $("${remote[@]}" image inspect --format '{{len .Config.Volumes}}' "$image") != 0 ]]; then
    echo "Unexpected automatic volumes declared by $image" >&2
    exit 2
fi
"${remote[@]}" create --pull=never --platform linux/amd64 --name "$name" \
    --gpus "device=$uuid" -e "NVIDIA_VISIBLE_DEVICES=$uuid" -e "G1_EXPECTED_GPU_UUID=$uuid" \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility -e "G1_SOURCE_COMMIT=$rev" -e ACCEPT_EULA=Y \
    --ipc=private --shm-size=2g --network bridge --security-opt=no-new-privileges:true \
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
