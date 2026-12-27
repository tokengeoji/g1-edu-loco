#!/bin/bash
set -euo pipefail
cd "${G1_EVAL_HOME:-$HOME/g1-local-eval}/milestones"
umask 077
code=${G1_MILESTONE_CODE:?}
export G1_METADATA_ONLY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=${1:?}
kind=${2:?}
[[ $kind =~ ^(shin|tip|outer|both|lift|frames)$ && $base =~ ^gpu1_[0-9a-z_]+$ ]]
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
 case "$kind" in
   lift|frames) cp "$code/physx/frame_offsets.py" "$d/source/";;
   *) cp transfer/added_geometry.py "$d/source/";;
 esac
 python3 - "$d" "$kind" "$base" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
kind=sys.argv[2];base=sys.argv[3]
s=Path('pilots')/base/'source/eng5_depth_hz_runner.py'
src=s.read_text()
assert src.count('    model = spec.compile()')==1
module='frame_offsets' if kind in ('lift','frames') else 'added_geometry'
src=src.replace('    model = spec.compile()','    from '+module+' import compile_scene\n    unitree,model = compile_scene(spec,'+repr(kind)+')')
src=src.replace('G1JointLimits.from_model(model,','G1JointLimits.from_model(unitree,')
if module=='frame_offsets':
    line='    data.qpos[2] += float(robot_cfg["init_state"]["pos"][2])'
    mark='    robot = SimpleNamespace()'
    assert src.count(line)==src.count(mark)==1
    if kind=='lift':
        src=src.replace(line,line+' + .010')
    src=src.replace(mark,'    assert abs(data.qpos[2] - truth["start_flat_z_m"] - .856) < 1.e-6\n'+mark)
(d/'source'/s.name).write_text(src)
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
if [[ "$kind" =~ ^(lift|frames)$ ]];then
 python3 -B "$code/last_tread.py" "$d"
 python3 -B "$code/conservative.py" "$d"
 if [[ "$kind" == frames ]];then
  cmp "$code/physx/frame_offsets.py" "$d/source/frame_offsets.py"
  # Both auxiliary replays must use the same kinematics as this diagnostic.
  for key in torso toe;do
   if ! test -s "$d/$key.json";then
    script=$(cat "$code/physx/frame_offsets.py";sed 's/m=mj.MjModel.from_xml_path(\(.*\))$/spec=mj.MjSpec();spec.from_file(\1);original,m=compile_scene(spec,"frames")/' "$code/$key.py")
    [[ $script == *'original,m=compile_scene('* ]]
    docker exec -i "${G1_MUJOCO_CONTAINER:-jsj-g1-mujoco-official}" env -u DISPLAY -u WAYLAND_DISPLAY OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' nice -n 18 python3 -B -c "$script" <"$d/traces.tar" >"$d/$key.tmp"
    mv "$d/$key.tmp" "$d/$key.json"
   fi
  done
 fi
 bash audit/recheck_subsets.sh "$d"
fi
python3 -B audit/bundle.py "$m"
touch "$d/ready"
