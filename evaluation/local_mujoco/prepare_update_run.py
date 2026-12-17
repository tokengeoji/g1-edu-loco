"""Prepare a separate run of the U100 evaluation with newer weights and identical settings."""
import argparse
from pathlib import Path
import shutil
import hashlib

ROOT = Path(__file__).resolve().parent

def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one occurrence in baseline script: {before!r}")
    return text.replace(before, after)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='New folder within this evaluation directory')
    parser.add_argument('--update', type=int, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    n = args.update
    if ROOT not in run.parents or n <= 100 or run.relative_to(ROOT).parts[0] != "runs":
        parser.error("Choose runs/<new folder> and an update >100")
    if run.exists() and any(p.name not in ('checkpoints','results','models','tests','.isaac') or
                            (p.name != 'checkpoints' and any(p.iterdir())) for p in run.iterdir()):
        parser.error("A previous run exists in this directory")
    for i in (0,1):
        p = run / 'checkpoints' / f'gpu{i}_u{n}.pt'
        print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
    for folder in ('models','tests','results'):
        (run / folder).mkdir(exist_ok=True)
    for folder in ('simulation','models/public_stair'):
        shutil.copytree(ROOT / folder, run / folder, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'eval_matrix.json',run / 'eval_matrix.json')
    scripts = ['export_pt_to_onnx.py','run_compare.py','run_mujoco.py','render_compare_grid.py',
               'render_replay.py','metrics.py','audit_sim_to_sim.py','isaac_eval.py','isaac_comparison.py',
               'isaac_stereo.py','render_isaac_replays.py','isaac_gallery.py','run_isaac_live.sh',
               'tests/verify_gallery.py','tests/verify_isaac.py','tests/verify_isaac_gallery.py']
    for name in scripts:
        source = ROOT / name
        s = source.read_text(encoding='utf8')
        for i in (0, 1):
            s = s.replace(f'gpu{i}_u100', f'gpu{i}_u{n}')
        s = s.replace('U100',f'U{n}').replace("100회 업데이트",f"{n}회 업데이트")
        if name == 'audit_sim_to_sim.py':
            # Only the U100 baseline has a braking diagnostic for its specific A-course exit.
            s = replace_once(s, f'if model == "gpu0_u{n}" and eid', 'if model == "gpu0_u100" and eid')
        if name == 'export_pt_to_onnx.py':
            s = replace_once(s,'update is not None and update != 100',f'update != {n}')
            s = replace_once(s,'expected update 100',f'expected update {n}')
        elif name == 'isaac_eval.py':
            s = replace_once(s,'update != 100:',f'update != {n}:')
            s = replace_once(s,'an update 100 checkpoint',f'an update {n} checkpoint')
        elif name == 'tests/verify_gallery.py':
            s = replace_once(s,'export["update"] == 100',f'export["update"] == {n}')
        elif name == 'tests/verify_isaac.py':
            s = replace_once(s,'"update": 100',f'"update": {n}')
        elif name == 'run_isaac_live.sh':
            check = next(line for line in s.splitlines() if 'range .Mounts' in line)
            mount = check.split('"',1)[1].rsplit('" ==',1)[0]
            s = replace_once(s, check, 'mount=' + mount + '\n' +
                 '[[ -n "$mount" && "$PWD" == "$mount/"* ]]\n' +
                 'eval_dir="/workspace/local-eval/${PWD#"$mount/"}"')
            s = replace_once(s,'docker exec -u 0', 'docker exec -u 0 -e "EVAL_DIR=$eval_dir"')
            s = replace_once(s,'/workspace/local-eval/isaac_eval.py','"$EVAL_DIR/isaac_eval.py"')
        (run / name).write_text(s, encoding='utf8')
        shutil.copymode(source, run / name)

if __name__ == '__main__':
    main()
