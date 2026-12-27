#!/bin/bash
set -eu
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
export OPENBLAS_NUM_THREADS=1
tag=$1;model=$2;begin=$3
for ((i=begin; i<=100; i+=${4:-12}));do
 n=$((101-i));if ((n>${4:-12}));then n=${4:-12};fi
 id=$tag$i
 if [[ ! -f physx/$id/end.json ]];then
  test "$(df -Pk .|awk 'END{print $4}')" -gt 4600000
  bash physx/headless.sh "$id" "$model" "$n" "$i" 7000
 fi
 if [[ ! -s physx/$id/verified.json ]];then
  python3 -B physx/check_ticks.py physx/"$id" >physx/"$id"/check.log 2>&1 || { tail -10 physx/"$id"/check.log;exit 2; }
 fi
 echo "$id verified $n"
done
