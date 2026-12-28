#!/bin/bash
# Fixed, CPU-only 100+100 replay. The live learner has a separate directory and no stdin control.
set -euo pipefail
umask 077
code=$(cd "$(dirname "$0")/.." && pwd)
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
root=$1
n=$2
[[ "$root" =~ ^physx/roll_f200b[a-z0-9_]*$ && $n =~ ^(0|[1-9][0-9]{1,6})$ ]] && ((n%50==0)) || exit 2
[[ $(df -Pk .|awk 'END{print $4}') -ge 6000000 ]] || exit 3
name=gpu1_f200b_$n
variant=${3:-both}
[[ $# -le 3 && "$variant" =~ ^(both|actor|encoder|slew|first3|reserve)$ ]] || exit 2
[[ "$n" != 0 || "$variant" = slew || "$variant" = first3 || "$variant" = reserve ]] || exit 2
if [[ "$variant" != both ]];then name=${name}_$variant;fi
d=pilots/$name
mkdir -p "$d/source"
exec 8>"$d/eval.lock"
flock -n 8
test ! -f "$d/ready" || exit 0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg
py=${G1_ADAPT_PYTHON:-$HOME/miniconda3/envs/g1-rpl-matched-mujoco/bin/python}
if ! test -s "$d/checkpoint.json";then
    if [[ "$variant" = both ]];then
        prep=("$code/physx/adapt_export.py" "$root" "$n" "$d")
    else
        prep=("$code/physx/cross_feedback.py" "$d" "$n" "$variant" prepare)
    fi
    "$py" -IB "${prep[@]}" >"$d/export.log" 2>&1 || { tail -12 "$d/export.log";exit 4; }
fi
ctr=jsj-g1-mujoco-official
if ! test -s "$d/traces.tar";then
    cp source/{matrix_50.json,eng5*.py} "$code"/{raw_eval.py,residual.py} "$d/source/"
    if [[ "$variant" = first3 || "$variant" = reserve ]];then cp "$code"/startup_frames.py "$d/source/";fi
    if [[ "$variant" = reserve ]];then cp "$code"/issue_bound.py "$d/source/";fi
    tmp=$(docker exec "$ctr" mktemp -d /tmp/g1-eval50-XXXXXXXX)
    [[ $tmp =~ ^/tmp/g1-eval50-[A-Za-z0-9]{8}$ ]]
    printf '%s\n' "$tmp" >"$d/local_tmp"
    tar cf - -C "$d" source "$name" after1/hardware.json |docker exec -i -w "$tmp" "$ctr" tar xf -
    docker exec -w "$tmp" "$ctr" env -u DISPLAY -u WAYLAND_DISPLAY OMP_NUM_THREADS=1 \
       OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' G1_F200B_PROBE=1 G1_RECORD_ACTOR_IMU=1 \
       nice -n 17 python3 -Bu source/raw_eval.py "$name" 10 |tee "$d/sim.log"
    docker exec -w "$tmp/output" "$ctr" cat "$name.jsonl" > "$d/trials.jsonl"
    test "$(wc -l <"$d/trials.jsonl")" -eq 200
    docker exec -w "$tmp/output" "$ctr" tar cf - "$name" > "$d/traces.part"
    mv "$d/traces.part" "$d/traces.tar"
fi
if ! test -e "$d/scratch_checked";then
    # The local checker hashes all NPZ against the tar before removing temporary copies.
    bash candidate/check_bound.sh "$name"
    touch "$d/scratch_checked"
fi
if [[ "$variant" = both ]];then
    "$py" -IB "$code/physx/adapt_parity.py" "$d"
else
    "$py" -IB "$code/physx/cross_feedback.py" "$d" "$n" "$variant" check
fi
python3 -B "$code/panel.py" source/matrix_50.json "$d"
python3 -B "$code/torque.py" "$d" |tee "$d/torque.log"
for item in strict support_geometry last_tread costs conservative;do
    python3 -B "$code/$item.py" "$d"
done
for item in torso toe;do
    docker exec -i "$ctr" env -u DISPLAY -u WAYLAND_DISPLAY OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' nice -n 18 python3 -B -c "$(cat "$code/$item.py")" <"$d/traces.tar" >"$d/$item.tmp"
    mv "$d/$item.tmp" "$d/$item.json"
done
G1_METADATA_ONLY=1 python3 -B audit/bundle.py "$name"
touch "$d/ready"
