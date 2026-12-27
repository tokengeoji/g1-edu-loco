#!/bin/bash
# Evaluate a single saved boundary, without changing live jobs.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
gpu=$1
update=$2
[[ $gpu =~ ^[01]$ && $update =~ ^[1-9][0-9]{2,5}$ ]] && ((update % 50 == 0)) || exit 2
model=gpu${gpu}_u$update
d=boundary/$model
mkdir -p "$d"
exec 9>"$d/evaluate.lock"
flock -n 9 || exit 3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
py=${G1_EXPORT_PYTHON:-$HOME/miniconda3/envs/g1-rpl-gym/bin/python}
history=${G1_HISTORY:-../results/2026-12-27-1026-audit-u677-u993}
[[ -s "$d/summary.json" && -s "$d/verified.json" && -e "$d/ready" ]] && exit 0
if [[ ! -s "$d/$model/meta.json" ]]; then
    if ! bash fetch.sh "$gpu" "$update"; then
        [[ -e "$d/records.ok" ]] && grep -q 'PyTorch vs ONNXRuntime parity check failed' "$d/export.log" || exit 4
        "$py" -IsB "$here/precision_export.py" "$d"
    fi
fi
"$py" -IsB "$here/checkpoint.py" "$d"
if [[ ! -s "$d/traces.tar" ]]; then
    [[ $(df -Pk . |awk 'END{print $4}') -ge 6000000 ]] || exit 5
    ctr=jsj-g1-mujoco-official
    tmp=$(docker exec "$ctr" mktemp -d /tmp/g1-eval50-XXXXXXXX)
    [[ $tmp =~ ^/tmp/g1-eval50-[A-Za-z0-9]{8}$ ]]
    echo "$tmp" > "$d/local_tmp"
    tar cf - source/matrix_50.json source/eng5*.py -C "$d" "$model" "after$gpu/hardware.json" |
        docker exec -i -w "$tmp" "$ctr" tar xf -
    docker exec -i -w "$tmp" "$ctr" sh -c 'cat >source/raw_eval.py' < "$here/raw_eval.py"
    docker exec -w "$tmp" "$ctr" env -u DISPLAY -u WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES='' \
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 G1_RECORD_ACTOR_IMU="$gpu" nice -n 16 \
        python3 -Bu source/raw_eval.py "$model" 12 |tee "$d/sim.log"
    docker exec -w "$tmp/output" "$ctr" cat "$model.jsonl" > "$d/trials.jsonl"
    [[ $(wc -l < "$d/trials.jsonl") -eq 200 ]]
    docker exec -w "$tmp/output" "$ctr" tar cf - "$model" > "$d/traces.part"
    mv "$d/traces.part" "$d/traces.tar"
fi
python3 "$here/verify_ticks.py" "$d/traces.tar" "$d/trials.jsonl" > "$d/verified.tmp"
mv "$d/verified.tmp" "$d/verified.json"
python3 "$here/panel.py" source/matrix_50.json "$d"
python3 "$here/torque.py" "$d" | tee "$d/torque.log"
python3 "$here/strict.py" "$d"
if [[ ! -s "$d/support_geometry.json" ]];then
    python3 "$here/support_geometry.py" "$d"
fi
if [[ ! -s "$d/last_tread.json" && -s "$d/support_geometry.json" ]];then
    python3 "$here/last_tread.py" "$d"
fi
if [[ ! -s "$d/torso.json" ]]; then
    docker exec -i jsj-g1-mujoco-official env -u DISPLAY -u WAYLAND_DISPLAY OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' nice -n 18 \
        python3 -B -c "$(cat "$here/torso.py")" < "$d/traces.tar" > "$d/torso.tmp"
    mv "$d/torso.tmp" "$d/torso.json"
fi
python3 "$here/costs.py" "$d"
if [[ ! -s "$d/toe.json" ]]; then
    docker exec -i jsj-g1-mujoco-official env -u DISPLAY -u WAYLAND_DISPLAY OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' nice -n 18 \
        python3 -B -c "$(cat "$here/toe.py")" < "$d/traces.tar" > "$d/toe.tmp"
    mv "$d/toe.tmp" "$d/toe.json"
fi
python3 "$here/training.py" boundary "$history"
mkdir -p reports upload
python3 "$here/report.py" boundary reports prior/checkpoints
test -s "reports/$model.md" && test -s "reports/$model.json" || exit 6
python3 "$here/pack.py" "$d"
touch "$d/ready"
