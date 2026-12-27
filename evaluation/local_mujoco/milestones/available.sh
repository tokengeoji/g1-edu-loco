#!/bin/bash
# One read-only inventory per GPU. Evaluate any saved, not-yet-verified boundaries locally.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
gpu=$1
[[ $gpu =~ ^[01]$ ]] || exit 2
mkdir -p audit
snapshot=audit/available-$(date -u +%Y%m%dT%H%M%SZ)-gpu$gpu.log
bash target.sh "$gpu" <<'REMOTE' | tee "$snapshot"
test -f /.dockerenv
date -u
printf 'directory %s\n' "$PWD"
pid=$(cat trainer.pid)
[[ $pid =~ ^[1-9][0-9]*$ ]]
ps -p "$pid" -o pid,ppid,stat,etime,comm
for p in $(pgrep -P "$pid" || true);do
    if [[ $(readlink "/proc/$p/cwd") == "$PWD-src" ]];then
        ps -p "$p" -o pid,ppid,stat,etime,comm
    fi
done
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv
df -h . |tail -1
latest=0
for j in update-*.json;do
    [[ $j =~ ^update-([0-9]{6})\.json$ ]] || continue
    n=$((10#${BASH_REMATCH[1]}))
    [[ -s ${j%.json}.pt ]] || continue
    if (( n>latest ));then latest=$n;fi
    if (( n>0 && n%50==0 ));then printf 'saved %d\n' "$n";fi
done
printf 'latest %d\n' "$latest"
REMOTE
df -h .|tail -1
while read -r mark u;do
    [[ $mark == saved ]] || continue
    d=boundary/gpu${gpu}_u$u
    if [[ ! -e "$d/ready" || ! -s "$d/verified.json" || ! -s "$d/summary.json" ]];then
        bash "$here/milestone.sh" "$gpu" "$u"
    fi
    if [[ ! -e "$d/sha_checked" ]];then
        printf 'Drive verification pending for GPU %d U%d\n' "$gpu" "$u"
    fi
done <"$snapshot"
