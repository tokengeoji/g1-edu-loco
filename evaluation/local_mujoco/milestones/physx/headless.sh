#!/bin/bash
set -euo pipefail
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
umask 077
[[ "$1" =~ ^[A-Za-z0-9_]+$ ]] && [[ "$2" =~ ^gpu1_[A-Za-z0-9_]+$ ]]
exec 9>physx/local.lock
flock -n 9
mkdir -m 700 "physx/$1"
image=$(docker inspect -f '{{.Image}}' "${G1_ISAAC_CONTAINER:?}")
[[ "$image" = "$(docker image inspect -f '{{.Id}}' "${G1_ISAAC_IMAGE:?}")" ]]
here=/workspace/local-eval/milestones
extra=()
if [[ ${G1_PAIRED:-0} == 1 ]];then
   [[ $6 == fit && $2 == gpu1_projected_200 ]]
   inputs=paired
   if [[ ${G1_PAIRED_ENTRY:-0} == 2 ]];then
       inputs=paired/neutral
       test "$4" -ge 151 && test -f "$inputs/source/anchor.json" || exit 2
   elif [[ ${G1_PAIRED_ENTRY:-0} == 1 ]];then
       inputs=paired/entry
       test "$4" -ge 101 && test -f "$inputs/source/anchor.json" || exit 2
   fi
   test -f "$inputs/fit.py" && test -d "$inputs/output" && test -d paired/output || exit 2
   extra=(-e G1_PAIRED=1 -v "$PWD/$inputs/fit.py:$here/physx/fit.py:ro" -v "$PWD/$inputs:$here/paired:ro"
          -v "$PWD/paired/output:$here/paired/output")
fi
docker run "${extra[@]}" -i --rm --pull never --network none --gpus device=0 --shm-size=2g -u 0 \
   -w "$here" -e NVIDIA_DRIVER_CAPABILITIES=all -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e OMNI_KIT_ALLOW_ROOT=1 \
   -v "$PWD/physx:$here/physx:ro" -v "$PWD/physx/$1:$here/physx/$1" \
   -v "$PWD/physx/lib/ort-lib:/workspace/ort-lib:ro" -v "$PWD/physx/lib/stair-model:/workspace/stair-model:ro" \
   -v "$PWD/../.isaac/unitree_rl_lab/source:/workspace/unitree_rl_lab/source:ro" \
   -v "$PWD/physx/lib/unitree_model:/workspace/unitree_model:ro" \
   -v "$PWD/source/matrix_50.json:$here/source/matrix_50.json:ro" \
   -v "$PWD/boundary/gpu1_u1000/after1/hardware.json:$here/boundary/gpu1_u1000/after1/hardware.json:ro" \
   -v "$PWD/pilots/$2/$2:$here/pilots/$2/$2:ro" \
   --entrypoint /bin/bash "$image" -s -- "$@" <<'EOS' >"physx/$1/log.txt" 2>&1
set -eu
umask 022
ulimit -c 0
unset DISPLAY WAYLAND_DISPLAY
export PYTHONFAULTHANDLER=1 VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json PYTHONPATH="/workspace/local-eval/milestones/physx/code:/workspace/local-eval/milestones/physx:/workspace/unitree_rl_lab/source/unitree_rl_lab:/workspace/local-eval/milestones/physx/lib:/workspace/ort-lib:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 G1_STAIR_TARGET_LIMIT=position-only G1_STAIR_DOMAIN_PROFILE=off
exec /isaac-sim/python.sh -Bu physx/trial.py "$@"
EOS
test -s "physx/$1/end.json"
