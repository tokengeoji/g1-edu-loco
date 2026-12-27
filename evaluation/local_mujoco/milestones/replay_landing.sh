#!/bin/bash
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
umask 077
code=$script_dir
mkdir -p extra
ctr=jsj-g1-mujoco-official
export OPENBLAS_NUM_THREADS=1
for d in "$@";do
  m=${d##*/}
  [[ "$d" == "pilots/$m" && ! -L "$d" && -s "$d/verified.json" && -s "$d/traces.tar" ]]
  [[ $m =~ ^gpu1_[a-z0-9_]+$ ]]
  prefix=geo
  selection=--geometry
  if [[ ${G1_CONFIRM_WALK:-0} == 1 ]];then
    prefix=confirmed
    selection=--confirmed
  fi
  b=extra/${prefix}_$m
  if ! test -e "$d/vertical_faces.json";then python3 -B "$code/load_check.py" "$d";fi
  python3 -B "$code/extended_walk.py" "$d" "$selection" > "$b.list"
  if [[ $(cat "$b.list") == '[]' ]];then echo "$m no extension";continue;fi
  if ! test -e "$b.tar";then
    tmp=$(docker exec "$ctr" mktemp -d /tmp/g1-extra-XXXXXXXX)
    [[ $tmp =~ ^/tmp/g1-extra-[a-zA-Z0-9]{8}$ ]]
    echo "$tmp" >"$b.tmp"
    tar cf - "$b.list" -C "$d" source "$m" after1/hardware.json |docker exec -i -w "$tmp" "$ctr" tar xf -
    docker exec -i -w "$tmp" "$ctr" env -u DISPLAY -u WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 18 python3 -Bu - "$b.list" "$m" <<'PY'
import sys,json
from pathlib import Path
from multiprocessing import get_context
p=Path('source/raw_eval.py')
s=p.read_text()
assert s.count('x>=origin+1. and')==1
p.write_text(s.replace('x>=origin+1. and','x>=origin+1.25 and'))
sys.path.insert(0,'source')
from raw_eval import trial
import raw_eval
raw_eval.mode = sys.argv[2]
jobs=json.loads(Path(sys.argv[1]).read_text())
assert all(a[0]==sys.argv[2] for a in jobs)
d=Path('output')/sys.argv[2]
d.mkdir(parents=True)
with get_context('fork').Pool(min(5,len(jobs))) as workers:
  rows=workers.map(trial,jobs)
(d/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
PY
    docker exec -w "$tmp" "$ctr" tar cf - source/raw_eval.py "$b.list" "output/$m" > "$b.part"
    mv "$b.part" "$b.tar"
  fi
  python3 -B "$code/extended_walk.py" "$d" "$b.tar" "$selection"
  if [[ $prefix == geo ]] && ! test -e "upload/${m}_geometry_land.tar";then ln "$b.tar" "upload/${m}_geometry_land.tar";fi
done
