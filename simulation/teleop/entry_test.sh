#!/bin/bash
# Author: Codex (IIC)
# Local Sim PC only. No display, SDK, DDS or user input.
set -euo pipefail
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
tar cf - \
    -C "$repo" src/g1stairs/monitoring/telemetry.py -C "$repo/simulation/mujoco" entry_alignment.py -C "$here" b0_stairs.py entry_trials.py stop_balance.py \
    -C "$repo/evaluation/local_mujoco/milestones" {raw_eval,residual,strict,support_geometry,verify_ticks}.py \
    -C "$input" "$model" after1/hardware.json source/{matrix_50.json,eng5_scene.py,eng5_depth_hz_runner.py,eng5_judge.py} |
    "${local_docker[@]}" exec -i -w "$stage" "$ctr" tar xf - --no-same-owner
program=entry_trials.py
references=no
if [[ ${1:-} == --attribution ]]; then
    [[ $# == 2 ]] || { echo "usage: entry_test.sh --attribution COUNT" >&2; exit 2; }
    shift
    program=entry_delta.py
    references=yes
fi
for mode in "$@"; do
    case $mode in
        public|u346|public_limit|u346_limit) references=yes ;;
    esac
done
if [[ $references == yes ]]; then
    tar cf - -C "$here" entry_delta.py \
        -C "$input/../gpu1_public" gpu1_public/{exported,params/env.yaml,export.json} \
        -C "$input/../gpu1_u346" gpu1_u346/{exported,params/env.yaml,export.json} |
        "${local_docker[@]}" exec -i -w "$stage" "$ctr" tar xf - --no-same-owner
fi
"${local_docker[@]}" exec -w "$stage" "$ctr" env -u DISPLAY -u WAYLAND_DISPLAY \
    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONPATH="$stage" nice -n 10 python3 -B "$program" "$@"
