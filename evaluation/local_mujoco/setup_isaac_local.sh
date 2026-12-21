#!/usr/bin/env bash
# Prepare the pinned, local Isaac Lab simulator. No training host or robot access.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
root="$PWD"
image="nvcr.io/nvidia/isaac-lab:2.3.0@sha256:f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20"
tag=jsj-g1-isaaclab:2.3.0
name=jsj-g1-isaaclab-local
revision=76a7c8fc0b772917400e1333384505e822b8e8e9
unitree=4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
for fs in "$root" "$(docker info --format '{{.DockerRootDir}}')"; do
    available="$(df -B1 --output=avail "$fs" | tail -1)"
    if (( available < 25000000000 )); then echo "Need 25 GB free on $fs" >&2; exit 1; fi
done
mkdir -p .isaac results/isaac
pinned=${image/:2.3.0@/@}
if ! docker image inspect "$pinned" >/dev/null 2>&1; then
    docker pull "$image"
fi
id="$(docker image inspect "$pinned" --format '{{.Id}}')"
docker tag "$id" "$tag"
if [[ ! -d .isaac/g1-edu-loco/.git ]]; then
    git clone --depth=1 -b dev https://github.com/tokengeoji/g1-edu-loco.git .isaac/g1-edu-loco
fi
git -C .isaac/g1-edu-loco cat-file -e "$revision^{commit}" ||
    git -C .isaac/g1-edu-loco fetch --depth=1 origin "$revision"
: "${DISPLAY:?Run on the local X11 desktop}"
xhost +local:docker
if docker inspect "$name" >/dev/null 2>&1; then
    [[ "$(docker inspect --format '{{.Image}}' "$name")" == "$id" ]] ||
        { echo "$name exists with a different image" >&2; exit 1; }
    [[ "$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/workspace/local-eval"}}{{.Source}}{{end}}{{end}}' "$name")" == "$root" ]] ||
        { echo "Unexpected local-eval mount in $name" >&2; exit 1; }
    docker start "$name" >/dev/null
else
    docker run -d --name "$name" --gpus all --shm-size=4g \
        -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all -e DISPLAY="$DISPLAY" \
        -e OMNI_KIT_ACCEPT_EULA=YES -e OMNI_KIT_ALLOW_ROOT=1 \
        -v /tmp/.X11-unix:/tmp/.X11-unix -v "$root:/workspace/local-eval" \
        --entrypoint /bin/bash "$tag" -c 'exec sleep infinity'
fi

if [[ -d "$HOME/g1-isaacsim-sim/assets/unitree_model" ]] &&
   ! docker exec "$name" test -d /workspace/unitree_model; then
    docker cp "$HOME/g1-isaacsim-sim/assets/unitree_model" "$name:/workspace/"
fi
docker exec -i -u 0 -e "PIN=$revision" -e "UNITREE_PIN=$unitree" "$name" bash -seu <<'IN_CONTAINER'
cd /workspace
# Trust only the two mounted Git sources for this checkout.
export GIT_CONFIG_GLOBAL="$(mktemp)"
trap 'rm -f "$GIT_CONFIG_GLOBAL"' EXIT
for repo in g1-edu-loco unitree_rl_lab; do
    git config --global --add safe.directory "/workspace/local-eval/.isaac/$repo"
    git config --global --add safe.directory "/workspace/local-eval/.isaac/$repo/.git"
done
if [[ ! -d g1-edu-loco/.git ]]; then
    # The cached repository may be shallow or still have its historical branch.
    git init -q -b dev g1-edu-loco
    git -C g1-edu-loco fetch --no-tags --depth=1 /workspace/local-eval/.isaac/g1-edu-loco "$PIN"
    git -C g1-edu-loco checkout --detach "$PIN"
    git -C g1-edu-loco remote add origin https://github.com/tokengeoji/g1-edu-loco.git
fi
test "$(git -C g1-edu-loco rev-parse HEAD)" = "$PIN"
test -z "$(git -C g1-edu-loco status --porcelain --untracked-files=no)"
if [[ ! -d unitree_rl_lab && -d local-eval/.isaac/unitree_rl_lab/.git ]]; then
    git clone --no-local /workspace/local-eval/.isaac/unitree_rl_lab unitree_rl_lab
    git -C unitree_rl_lab remote set-url origin https://github.com/unitreerobotics/unitree_rl_lab.git
fi
if [[ ! -d stair-model ]]; then cp -r local-eval/models/public_stair stair-model; fi
cd g1-edu-loco
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=90
export PIP_FIND_LINKS=/workspace/local-eval/.isaac/wheels
if test -f "$PIP_FIND_LINKS/argcomplete-3.8.0-py3-none-any.whl" && compgen -G "$PIP_FIND_LINKS/onnxruntime-1.23.2-*.whl" >/dev/null; then
    (cd "$PIP_FIND_LINKS" && sha256sum -c <<'WHEELS'
1fcc7b143e22a22b04629773a40751fb78976bc9cc0912f1fef6c70b51b48ef9  argcomplete-3.8.0-py3-none-any.whl
da44b99206e77734c5819aa2142c69e64f3b46edc3bd314f6a45a932defc0b3e  onnxruntime-1.23.2-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
WHEELS
    )
    export PIP_NO_INDEX=1
fi
bash simulation/isaaclab/prepare.sh
test "$(git -C /workspace/unitree_rl_lab rev-parse HEAD)" = "$UNITREE_PIN"
test "$(cat /workspace/isaaclab/VERSION)" = 2.3.0
grep -q '^5\.1\.0' /isaac-sim/VERSION
export PYTHONPATH="/workspace/ort-lib:${PYTHONPATH:-}"
if ! /isaac-sim/python.sh -c 'import argcomplete, onnxruntime; assert onnxruntime.__version__=="1.23.2"' 2>/dev/null; then
    /isaac-sim/python.sh -m pip install --target /workspace/ort-lib --no-deps argcomplete==3.8.0 onnxruntime==1.23.2
fi
/isaac-sim/python.sh -c 'import torch, onnx, onnxruntime, argcomplete, importlib.metadata as m; print(torch.cuda.get_device_name(0),torch.__version__,onnxruntime.__version__,m.version("unitree_rl_lab"),m.version("rsl-rl-lib"))'
cat /isaac-sim/VERSION /workspace/isaaclab/VERSION
git rev-parse HEAD
IN_CONTAINER
