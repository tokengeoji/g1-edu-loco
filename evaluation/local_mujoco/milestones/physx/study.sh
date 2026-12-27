#!/bin/bash
set -euo pipefail
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
umask 077
code=${G1_MILESTONE_CODE:?}
export G1_METADATA_ONLY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=${1:?}
kind=${2:?}
[[ $kind =~ ^(shin|tip|outer|both)$ && $base =~ ^gpu1_[0-9a-z_]+$ ]]
m=${base}_usd_${kind}
d=pilots/$m
if ! test -d "$d";then
 mkdir -p "$d/after1"
 cp -rT "pilots/$base/source" "$d/source"
 cp -rT "pilots/$base/$base" "$d/$m"
 cp "pilots/$base/after1/hardware.json" "$d/after1/"
fi
exec 8>"$d/lock";flock -n 8
if ! test -e "$d/traces.tar";then
 cp transfer/added_geometry.py "$d/source/"
 python3 - "$d" "$kind" "$base" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
kind=sys.argv[2];base=sys.argv[3]
s=Path('pilots')/base/'source/eng5_depth_hz_runner.py'
src=s.read_text()
assert src.count('    model = spec.compile()')==1
(d/'source'/s.name).write_text(src.replace('    model = spec.compile()','    from added_geometry import compile_scene\n    unitree,model = compile_scene(spec,'+repr(kind)+')').replace('G1JointLimits.from_model(model,','G1JointLimits.from_model(unitree,'))
p=d/d.name/'meta.json'
obj=json.loads(p.read_text());obj['model_name']=d.name;p.write_text(json.dumps(obj))
PY
 for x in residual.json feedback.onnx feedback.json exported/actor.onnx exported/0-depth_encoder.onnx;do cmp "pilots/$base/$base/$x" "$d/$m/$x";done
 bash candidate/run_new.sh "$m" "${3:-6}"
fi
if ! test -s "$d/verified.json";then bash candidate/check_bound.sh "$m";fi
python3 -B "$code/panel.py" source/matrix_50.json "$d"
python3 -B "$code/torque.py" "$d"
python3 -B "$code/strict.py" "$d"
python3 -B "$code/support_geometry.py" "$d"
python3 -B "$code/costs.py" "$d"
python3 -B audit/bundle.py "$m"
touch "$d/ready"
