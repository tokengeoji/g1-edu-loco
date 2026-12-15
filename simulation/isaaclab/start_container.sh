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
base=nvcr.io/nvidia/isaac-lab:2.3.0@sha256:f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20
image=jsj-g1-isaaclab:2.3.0
name=jsj-g1-stair-a6000-1
if "${remote[@]}" container inspect "$name" >/dev/null 2>&1; then
    echo "Container $name already exists. Inspect or resume the existing container." >&2
    exit 2
fi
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
    pinned=${base/:2.3.0@/@}
    if ! pinned_id=$("${remote[@]}" image inspect --format '{{.Id}}' "$pinned") ||
        [[ $("${remote[@]}" image inspect --format '{{.Id}}' "$image") != "$pinned_id" ]]; then
        echo "Image tag $image has unexpected base provenance; inspect the existing image" >&2
        exit 2
    fi
fi
if [[ $("${remote[@]}" image inspect --format '{{len .Config.Volumes}}' "$image") != 0 ]]; then
    echo "Unexpected automatic volumes declared by $image" >&2
    exit 2
fi
"${remote[@]}" create --pull=never --platform linux/amd64 --name "$name" \
    --gpus device=1 -e NVIDIA_VISIBLE_DEVICES=1 \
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
    cd /workspace/g1-edu-loco
    source simulation/isaaclab/workspace_gpu.sh
    bash simulation/isaaclab/prepare.sh
'
echo "Prepared $name using host GPU 1, project commit $rev"
