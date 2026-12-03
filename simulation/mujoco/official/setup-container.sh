#!/usr/bin/env bash
# Author: Codex (IIC)
set -euo pipefail

image_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
workspace=$(cd -- "$image_dir/../../.." && pwd -P)
container=jsj-g1-mujoco-official
image=g1-jsj:unitree-rl-mujoco
workspace_label=org.iic.g1.mujoco-workspace

if docker container inspect "$container" >/dev/null 2>&1; then
    current_workspace=$(docker inspect --format "{{index .Config.Labels \"$workspace_label\"}}" "$container")
    if [[ $current_workspace != "$workspace" ]]; then
        echo "Container $container already exists with another configuration or project directory." >&2
        echo "Inspect its mounts and files before replacing it. See docs/sim/README.md." >&2
        exit 1
    fi
else
    memory_bytes=$(docker info --format '{{.MemTotal}}')
    devices=$(docker info --format '{{range .DiscoveredDevices}}{{println .ID}}{{end}}' 2>/dev/null) || devices=
    if [[ -z $devices ]] && command -v nvidia-ctk >/dev/null; then
        devices=$(nvidia-ctk cdi list 2>/dev/null) || devices=
    fi
    gpu_args=()
    if grep -Fxq 'nvidia.com/gpu=all' <<< "$devices"; then
        gpu_args=(--device nvidia.com/gpu=all --env __NV_PRIME_RENDER_OFFLOAD=1 --env __GLX_VENDOR_LIBRARY_NAME=nvidia)
        echo "Graphics and CUDA: all NVIDIA CDI GPUs."
    else
        echo "No NVIDIA CDI device detected. Using software rendering on the CPU." >&2
    fi
    docker build --tag "$image" "$image_dir"
    docker create --name "$container" --label "$workspace_label=$workspace" \
        --init --user "$(id -u):$(id -g)" --workdir /workspace \
        --volume "$workspace:/workspace" --volume /tmp/.X11-unix:/tmp/.X11-unix:ro \
        --env "DISPLAY=${DISPLAY:-:0}" "${gpu_args[@]}" --shm-size "${memory_bytes}b" \
        --network none --cap-drop ALL --security-opt no-new-privileges \
        "$image"
fi

docker start "$container"
# Upgrade the original 12-axis workspace in place, including offline containers.
if ! docker exec "$container" sh -ec \
    'test -r /opt/unitree_g1_velocity/policy.onnx && test -r /opt/unitree_g1_velocity/deploy.yaml && python -c "import onnxruntime"'; then
    bundle_dir=$(mktemp -d)
    trap 'rm -rf -- "$bundle_dir"' EXIT
    docker build --target edu-bundle --output "type=tar,dest=$bundle_dir/edu.tar" "$image_dir"
    docker exec -i --user 0 "$container" sh -ec '
        bundle=$(mktemp -d)
        trap '\''rm -rf -- "$bundle"'\'' EXIT
        tar -xf - -C "$bundle"
        sh "$bundle/install-edu.sh"
    ' <"$bundle_dir/edu.tar"
fi
for cmd in g1-sim g1; do
    if ! docker exec "$container" sh -c 'command -v "$1"' sh "$cmd" >/dev/null; then
        docker exec --user 0 "$container" ln -s "/workspace/simulation/mujoco/official/$cmd" "/usr/local/bin/$cmd"
    fi
done
echo "Open a shell: docker exec -it $container bash"
echo "Start the G1 EDU 29-DoF simulation inside the container: g1-sim"
echo "In separate shells, start the modules you need: g1 teleop, g1 camera start, g1 lidar start."
