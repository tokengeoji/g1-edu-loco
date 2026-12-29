#!/bin/bash
# Author: Codex (IIC)
# Local Linux Sim PC only. Never modify the installed operator or start another controller.
set -euo pipefail
if [[ $# -eq 2 && $2 == --stopped ]]; then
    set -- "$1" 1 --stopped
fi
if [[ ! -t 0 || ! -t 1 || ! ${1:-} =~ ^(up|down)$ || ! ${2:-1} =~ ^([1-9][0-9]?|100)$ ||
      ( $# -eq 3 && $3 != --stopped ) || $# -gt 3 ]]; then
    echo '사용법 · simulation/teleop/stairs.sh up|down [1~100] [--stopped] · 로컬 MuJoCo 터미널 전용' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
model=gpu1_physxfit_200
input=${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones/pilots/$model
ctr=jsj-g1-mujoco-official
local_docker=(docker --host unix:///var/run/docker.sock)
stage=$("${local_docker[@]}" exec "$ctr" mktemp -d /tmp/g1-b0-XXXXXXXX)
[[ $stage =~ ^/tmp/g1-b0-[A-Za-z0-9]{8}$ ]]
cleanup() {
    "${local_docker[@]}" exec "$ctr" python3 -c 'import shutil,sys;shutil.rmtree(sys.argv[1])' "$stage"
}
trap cleanup EXIT
tar cf - -C "$repo/src" g1_teleop/{__init__,__main__,control}.py \
    -C "$repo" src/g1stairs/monitoring/telemetry.py -C "$repo/simulation/mujoco" entry_alignment.py \
    -C "$here" b0_stairs.py entry_trials.py stop_balance.py \
    -C "$repo/evaluation/local_mujoco/milestones" {raw_eval,residual,strict,support_geometry,verify_ticks}.py \
    -C "$input" "$model" after1/hardware.json source/{matrix_50.json,eng5_scene.py,eng5_depth_hz_runner.py,eng5_judge.py} |
    "${local_docker[@]}" exec -i -w "$stage" "$ctr" tar xf - --no-same-owner
"${local_docker[@]}" exec -it "$ctr" env -u DISPLAY -u WAYLAND_DISPLAY \
    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$stage" G1_SIM_ENTRY="${3:-}" \
    g1 teleop --stairs "$1" --stair-start "${2:-1}"
