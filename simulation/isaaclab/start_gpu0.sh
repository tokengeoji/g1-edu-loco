#!/usr/bin/env bash
# Author: Codex
# Run with Bash on the A6000 Docker host. All workspace files stay inside containers.
set -euo pipefail
source_id=${1:-jsj-g1-stair-a6000-1}
target=jsj-g1-stair-a6000-0
project=/workspace/g1-edu-loco
work=/workspace/g1-edu-loco
image=$(docker inspect --type container -f '{{.Image}}' "$source_id")
rev=$(docker exec "$source_id" git -C "$project" rev-parse refs/heads/dev)
[[ $image == sha256:* && $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
if ! docker container inspect "$target" >/dev/null 2>&1; then
    docker create --name "$target" --hostname g1-gpu0 --pull=never --platform linux/amd64 \
        --gpus device=0 -e NVIDIA_VISIBLE_DEVICES=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
        -e ACCEPT_EULA=Y -e "G1_SOURCE_COMMIT=$rev" -e "PYTHONPATH=$work:/workspace/ort-lib" \
        --ipc=private --shm-size=2g --network bridge --security-opt=no-new-privileges:true \
        --label org.iic.purpose=g1-stair-sim --label "org.iic.gpu0.seed=$rev" \
        --workdir /workspace --entrypoint /usr/bin/sleep "$image" infinity
fi
id=$(docker inspect --type container -f '{{.Id}}' "$target")
identity=$(docker inspect -f '{{.Image}} {{index .Config.Labels "org.iic.gpu0.seed"}} {{len .Mounts}} {{.HostConfig.Privileged}} {{json (index .HostConfig.DeviceRequests 0).DeviceIDs}}' "$id")
# The first deployment already has its pinned checkout and assets, but lacked argcomplete.
first_seed=ae6ca1fca820268c6a0c1fac09b74f916cbe5700
if [[ $identity != "$image $rev 0 false [\"0\"]" && $identity != "$image $first_seed 0 false [\"0\"]" ]]; then
    echo "Existing $target does not match this GPU 0 setup. Left untouched." >&2
    exit 2
fi
if [[ $(docker inspect -f '{{.State.Running}}' "$id") != true ]]; then
    docker start "$id"
fi
if ! docker exec "$id" test -f /workspace/.gpu0-seeded; then
    if [[ $identity != "$image $rev "* ]]; then
        echo "Incomplete source transfer from an older revision. Left untouched." >&2
        exit 2
    fi
    docker exec "$source_id" /isaac-sim/python.sh "$project/simulation/isaaclab/gpu0_seed.py" |
        docker exec -i "$id" tar -xf - -C /workspace
    docker exec "$id" touch /workspace/.gpu0-seeded
fi
# Transfer the small dependency separately so a previously seeded workspace can resume.
if ! docker exec "$id" test -f /workspace/.jsj-g1-prepared-commit; then
    docker exec "$source_id" /isaac-sim/python.sh "$project/simulation/isaaclab/gpu0_seed.py" --wheels |
        docker exec -i "$id" tar -xf - -C /workspace
fi
docker exec -w "$work" "$id" bash -euc '
    source simulation/isaaclab/workspace_gpu.sh
    test "$(git rev-parse HEAD)" = "$G1_SOURCE_COMMIT"
    # The original immutable seed predates the dev branch migration.
    if [[ "$G1_SOURCE_COMMIT" != ae6ca1fca820268c6a0c1fac09b74f916cbe5700 ]]; then
        test "$(git branch --show-current)" = dev
    fi
    if [[ ! -f /workspace/.jsj-g1-prepared-commit ]]; then
        for tool in codex/bin/codex agy python/bin/python3 Development_Settings/devctl; do
            ln -sfn "/workspace/tools/$tool" "/usr/local/bin/${tool##*/}"
        done
        mkdir -p /root/.agents/skills
        ln -sfn /workspace/tools/Development_Settings/templates /root/.agents/skills/devctl-routing
        PIP_NO_INDEX=1 PIP_FIND_LINKS=/workspace/.gpu0-wheels bash simulation/isaaclab/prepare.sh
        /isaac-sim/python.sh -c "import argcomplete, importlib.metadata as m; print(m.version(\"argcomplete\"))"
        install -m 755 simulation/isaaclab/train_gpu0.sh /usr/local/bin/g1-train
        codex --version
        /isaac-sim/python.sh -c "import onnxruntime as ort; print(ort.__version__)"
        printf "%s\n" "$G1_SOURCE_COMMIT" > /workspace/.jsj-g1-source-commit
        mkdir -p /workspace/runs
        check=$(mktemp -d /workspace/runs/gpu0-check.XXXXXXXX)
        /isaac-sim/python.sh simulation/isaaclab/preflight.py --output "$check/runtime.json"
        /isaac-sim/python.sh -m unittest simulation.isaaclab.test_stair_sequential \
            simulation.isaaclab.test_stair_sequential_collect simulation.isaaclab.test_stair_sequential_sensors
        printf "%s\n" "$G1_SOURCE_COMMIT" > /workspace/.jsj-g1-prepared-commit
    fi
    echo "Ready on $actual_gpu | $G1_SOURCE_COMMIT | 4 up or 4 down, 17 cm rise, 33 cm tread"
'
exec docker exec -it -w "$work" "$id" bash -ec 'source simulation/isaaclab/workspace_gpu.sh && exec bash -i'
