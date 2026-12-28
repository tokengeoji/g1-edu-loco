#!/bin/bash
# Local offline training sample for attribution. No remote connection.
set -euo pipefail
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
umask 077
tag=${1:?}; n=${2:?}; windows=${3:-2}; seed=${4:-31001}
[[ "$tag" =~ ^roll_[a-z0-9_]+$ && "$n" =~ ^[0-9]{3,5}$ && "$windows" =~ ^[1-4]$ && "$seed" =~ ^[0-9]{4,7}$ ]]
exec 9>physx/local.lock
flock -n 9
code=${G1_MILESTONE_CODE:?}
out=physx/$tag
entry=ppo_batch
if [[ $# == 6 ]];then
  [[ "$5" =~ ^roll_[a-z0-9_]+$ && "$6" =~ ^roll_[a-z0-9_]+$ && "$5" != "$6" ]]
  entry=ppo_direction
  windows=$5;seed=$6
else
  test $# -le 4
fi
meta=boundary/gpu1_u${n}/after1
ck=$(printf 'update-%06d' "$n")
run=$(python3 -B -c 'import sys,json;print(json.load(open(sys.argv[1]))["run_id"])' "$meta/$ck.json")
[[ "$run" =~ ^g1-stair-gpu1-[a-z0-9-]+$ ]]
par=${G1_PARENT_JSON:?}
test -s "$par" && test -s "$meta/$ck.pt" && test -s "$meta/hardware.json" || exit 2
im=$(docker inspect -f '{{.Image}}' "${G1_ISAAC_CONTAINER:?}")
test "$im" = "$(docker image inspect -f '{{.Id}}' "${G1_ISAAC_IMAGE:?}")"
mkdir -m700 "$out"
here=/workspace/local-eval/milestones
extra=()
if [[ ${G1_PPO_COMPARE:-} =~ ^(mirror|half)$ ]]; then
    [[ $entry == ppo_direction && $n == 1250 && $windows == roll_u1250c && $seed == roll_u1250h ]]
    extra=(-e "G1_PPO_COMPARE=$G1_PPO_COMPARE")
    for f in gpu1_ppo_1250_{c,h}_{batch,ticks}{0,1}.npz;do
        test -s "upload/$f"
        extra+=(-v "$PWD/upload/$f:$here/upload/$f:ro")
    done
fi
arm=${G1_PPO_ARM:-}
if [[ -n "$arm" ]];then
    [[ $entry == ppo_batch && $n == 1250 && $windows == 2 ]]
    [[ ( $seed == 41873 && $arm == early_noise && ${G1_ADAPT:-} == f200b ) ||
       ( $seed =~ ^3100[34]$ && $arm =~ ^(parent|pooled|by_direction|heading|early|early_noise|latest_noise)$ ) ||
       ( $seed =~ ^3100[56]$ && $arm =~ ^(parent|rate|half)$ ) ]]
    extra=(-e "G1_PPO_ARM=$arm")
    if [[ ${G1_ADAPT:-} == f200b ]];then
        [[ $arm == early_noise && $seed == 41873 && $G1_FEEDBACK == gpu1_physxfit_200 ]]
        extra+=(-e G1_ADAPT=f200b)
        if [[ -n ${G1_ADAPT_RESUME:-} ]];then
            [[ $G1_ADAPT_RESUME =~ ^physx/roll_f200b[a-z0-9_]*/update-[0-9]{6}[.]pt$ ]]
            sha=$(cut -d' ' -f1 "${G1_ADAPT_RESUME%.pt}.sha256")
            [[ "$sha" =~ ^[0-9a-f]{64}$ ]]
            extra+=(-e "G1_ADAPT_RESUME=$sha" -v "$PWD/$G1_ADAPT_RESUME:$here/resume.pt:ro")
        fi
    fi
    if [[ $arm == early || $arm == early_noise ]];then
        parent=${G1_EARLY_UPDATE:?}
        test -s "$parent"
        extra+=(-v "$parent:$here/early.pt:ro")
        if [[ -n ${G1_FEEDBACK:-} ]]; then
            [[ $arm == early_noise && $G1_FEEDBACK =~ ^gpu1_(cap10_550|physxfit_200)$ ]]
            test -s "pilots/$G1_FEEDBACK/$G1_FEEDBACK/feedback.onnx"
            extra+=(-e "G1_FEEDBACK=$G1_FEEDBACK" -v "$PWD/pilots/$G1_FEEDBACK:$here/pilots/$G1_FEEDBACK:ro")
        fi
    elif [[ $arm == rate || $arm == half ]];then
        for f in gpu1_ppo_1250_{c,h}_{batch,ticks}{0,1}.npz;do
            test -s "upload/$f"
            extra+=(-v "$PWD/upload/$f:$here/upload/$f:ro")
        done
    elif [[ "$arm" == pooled || "$arm" == by_direction ]];then
        for f in gpu1_ppo_1250_{a,b}_{batch,ticks}{0,1}.npz;do
            if [[ -s "upload/$f" ]];then
                extra+=(-v "$PWD/upload/$f:$here/upload/$f:ro")
            fi
        done
    fi
fi
docker run "${extra[@]}" --rm --network none --pull never --gpus device=0 --shm-size=2g -u 0 -i -w "$here" \
 -e NVIDIA_DRIVER_CAPABILITIES=all -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e OMNI_KIT_ALLOW_ROOT=1 \
 -v "$PWD/physx:$here/physx:ro" -v "$PWD/$out:$here/output" \
 -v "$PWD/physx/lib/stair-model:/workspace/stair-model:ro" \
 -v "$PWD/physx/lib/unitree_model:/workspace/unitree_model:ro" \
 -v "$PWD/../.isaac/unitree_rl_lab/source:/workspace/unitree_rl_lab/source:ro" \
 -v "$PWD/$meta/$ck.pt:$here/input.pt:ro" -v "$PWD/$meta/$ck.json:$here/input.json:ro" \
 -v "$PWD/$meta/hardware.json:$here/hardware.json:ro" \
 -v "$par:/workspace/runs/$run/parent.json:ro" -v "$code:$here/code:ro" \
 --entrypoint /bin/bash "$im" -s -- "$entry" "$windows" "$seed" <<'EOS' >"$out/log.txt" 2>&1
set -eu
umask 022
ulimit -c 0
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH="$PWD/physx/code:$PWD/physx:$PWD/code:/workspace/unitree_rl_lab/source/unitree_rl_lab:$PWD/physx/lib:$PWD/physx/lib/ort-lib:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
entry=$1; shift
exec /isaac-sim/python.sh -Bu "code/physx/$entry.py" "$@"
EOS
if [[ ${G1_ADAPT:-} == f200b ]];then
    echo "Local adaptation returned. Inspect its log and the last sealed checkpoint." >&2
    exit 1
fi
test -s "$out/sample.json"
du -sh "$out"
