#!/usr/bin/env bash
# Author: Codex (IIC)
set -euo pipefail

image_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
workspace=$(cd -- "$image_dir/../../.." && pwd -P)
container=jsj-g1-mujoco-official
image=g1-jsj:unitree-rl-mujoco
workspace_label=org.iic.g1.mujoco-workspace

case "$#" in
    0) ;;
    1) if [[ $1 != --stairs ]]; then echo "Usage: $0 [--stairs]" >&2; exit 2; fi ;;
    *) echo "Usage: $0 [--stairs]" >&2; exit 2 ;;
esac

if docker container inspect "$container" >/dev/null 2>&1; then
    current_workspace=$(docker inspect --format "{{index .Config.Labels \"$workspace_label\"}}" "$container")
    if [[ $current_workspace != "$workspace" ]]; then
        echo "Container $container belongs to a different workspace. See docs/sim/reference.md." >&2
        exit 1
    fi
fi

# Finish the new image before stopping an older simulator. The bind mount and
# the renamed container preserve editable scenes, captures and the old layer.
if [[ ${1:-} == --stairs ]]; then
    python3 "$workspace/simulation/policy/prepare.py"
fi
docker build --file "$image_dir/Dockerfile" --tag "$image" "$workspace"
new_id=$(docker image inspect "$image" --format '{{.Id}}')
old_id=$(docker inspect --format '{{.Image}}' "$container" 2>/dev/null || true)
if [[ $old_id != "$new_id" ]]; then
    memory_bytes=$(docker info --format '{{.MemTotal}}')
    devices=$(docker info --format '{{range .DiscoveredDevices}}{{println .ID}}{{end}}' 2>/dev/null) || devices=
    if [[ -z $devices ]] && command -v nvidia-ctk >/dev/null; then
        devices=$(nvidia-ctk cdi list 2>/dev/null) || devices=
    fi
    gpu_args=()
    if grep -Fxq 'nvidia.com/gpu=all' <<< "$devices"; then
        gpu_args=(--device nvidia.com/gpu=all --env __NV_PRIME_RENDER_OFFLOAD=1 --env __GLX_VENDOR_LIBRARY_NAME=nvidia)
    fi
    previous=
    was_running=false
    if [[ -n $old_id ]]; then
        previous="${container}-backup-$(date +%Y%m%d-%H%M%S)-$$"
        was_running=$(docker inspect --format '{{.State.Running}}' "$container")
        docker rename "$container" "$previous"
        docker stop "$previous"
        echo "Previous container saved as $previous"
    fi
    if ! docker create --name "$container" --label "$workspace_label=$workspace" \
        --init --user "$(id -u):$(id -g)" --workdir /workspace \
        --volume "$workspace:/workspace" --volume /tmp/.X11-unix:/tmp/.X11-unix:ro \
        --env "DISPLAY=${DISPLAY:-:0}" "${gpu_args[@]}" --shm-size "${memory_bytes}b" \
        --network none --cap-drop ALL --security-opt no-new-privileges "$image" || ! docker start "$container"; then
        if [[ -n $previous ]]; then
            if docker container inspect "$container" >/dev/null 2>&1; then
                docker rename "$container" "$container-failed-$$"
            fi
            docker rename "$previous" "$container"
            if [[ $was_running == true ]]; then docker start "$container"; fi
        fi
        exit 1
    fi
else
    docker start "$container"
fi
echo "Shell: docker exec -it $container bash"
echo "Start MuJoCo and its SDK2 sport service: g1-sim"
echo "In other shells: g1 teleop, g1 camera start, g1 lidar start"
if [[ ${1:-} == --stairs ]]; then
    echo "Stair policy with depth: g1 stairs run --step-height 0.075 --viewer --show-depth"
fi
