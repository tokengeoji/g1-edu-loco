#!/bin/bash
# Run in the local milestones directory with the same raw evaluator as B6500.
set -euo pipefail
umask 077
c=$(cd "$(dirname "$0")" && pwd)
key=$1
[[ $key =~ ^(b6500_raw|b6500_clip|u1528_f200)$ ]]
m=gpu1_check_$key
d=pilots/$m
mkdir -p "$d/source"
exec 8>"$d/eval.lock"
flock -n 8
[[ ! -e $d/ready ]] || exit 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
ctr=jsj-g1-mujoco-official
if [[ ! -s $d/traces.tar ]];then
  [[ $(df -Pk .|awk 'END{print $4}') -ge 6000000 ]]
  "${G1_ADAPT_PYTHON:-$HOME/miniconda3/envs/g1-rpl-matched-mujoco/bin/python}" -IB "$c/feedback_ablation.py" "$key"
  cp pilots/gpu1_f200b_6500/source/{matrix_50.json,eng5*.py,residual.py,raw_eval.py} "$d/source/"
  cmp "$c/raw_eval.py" "$d/source/raw_eval.py"
  tmp=$(docker exec "$ctr" mktemp -d /tmp/g1-eval50-XXXXXXXX)
  [[ $tmp =~ ^/tmp/g1-eval50-[A-Za-z0-9]{8}$ ]]
  echo "$tmp" > "$d/local_tmp"
  tar cf - -C "$d" source "$m" after1/hardware.json |docker exec -i -w "$tmp" "$ctr" tar xf -
  docker exec -w "$tmp" "$ctr" env -u DISPLAY -u WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 G1_RECORD_ACTOR_IMU=1 nice -n 17 python3 -Bu source/raw_eval.py "$m" 9 |tee "$d/sim.log"
  docker exec -w "$tmp/output" "$ctr" cat "$m.jsonl" > "$d/trials.jsonl"
  docker exec -w "$tmp/output" "$ctr" tar cf - "$m" > "$d/traces.part"
  mv "$d/traces.part" "$d/traces.tar"
fi
if [[ ! -s $d/verified.json ]];then bash candidate/check_bound.sh "$m";fi
python3 -B "$c/panel.py" source/matrix_50.json "$d"
python3 -B "$c/torque.py" "$d" |tee "$d/torque.log"
for item in strict support_geometry last_tread costs conservative; do python3 -B "$c/$item.py" "$d";done
G1_METADATA_ONLY=1 python3 -B audit/bundle.py "$m"
touch "$d/ready"
