"""Create a separate simulation-only copy for a single right ankle pitch lead experiment."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def replace_one(path, before, after):
    s = path.read_text()
    if s.count(before) != 1:
        raise ValueError('unexpected controller implementation')
    s = s.replace(before, after)
    compile(s, str(path), 'exec')
    path.write_text(s)


def prepare(n, ms):
    if ms not in (24,30) or n < 500 or n % 50:
        raise ValueError('expected a cap checkpoint and registered lead time')
    parent = Path('pilots') / f'gpu1_cap10_{n}'
    dest = parent.with_name(f'gpu1_pitch{ms}_{n}')
    src = parent / parent.name
    old = read(src/'residual.json')
    state = Path('refine/records') / f'update-{n:06d}.json'
    assert (parent/'ready').is_file() and read(parent/'verified.json')['verified']
    assert old['training_checkpoint']==sha(state) and old['theta']==read(state)['center']
    assert old['protect_sha256']==sha(parent/'source/protect.py')
    assert old['forecast'][0]==.018 and old['forecast'][-1]==.10
    assert sha(src/'feedback.onnx')==read(src/'feedback.json')['feedback_sha256']
    assert sha(src/'residual.json')==read(src/'feedback.json')['recipe_sha256']
    dest.mkdir(exist_ok=False)
    for folder in ('source', 'after1'):
        shutil.copytree(parent/folder, dest/folder)
    model = dest / dest.name
    shutil.copytree(src, model, ignore=shutil.ignore_patterns('feedback.onnx','feedback.json'))
    for name in ('exported/actor.onnx','exported/0-depth_encoder.onnx'):
        assert sha(src/name)==sha(model/name)
    assert sha(parent/'source/raw_eval.py')==sha(dest/'source/raw_eval.py')
    protection = dest/'source/protect.py'
    exporter = dest/'source/export_residual.py'
    sec = ms/1000
    replace_one(protection,'    df=q[25:]+lead*qd[25:]',
                f'    df=q[25:]+lead*qd[25:]\n    df[1]=q[26]+{sec}*qd[26]')
    replace_one(exporter,'pos=q[:,axis]+f[0]*velocity[:,axis]',
                f'pos=q[:,axis]+({sec} if axis==26 else f[0])*velocity[:,axis]')
    updated = dict(old, right_pitch_lead_s=sec, source_policy_sha256=sha(src/'residual.json'),
                   protect_sha256=sha(protection))
    recipe = model/'residual.json'
    recipe.write_text(json.dumps(updated,sort_keys=True))
    meta = read(src/'meta.json')
    meta.update(model_name=dest.name,pt_sha256=sha(recipe))
    (model/'meta.json').write_text(json.dumps(meta,sort_keys=True))
    print(dest,sha(state),sha(recipe))


if __name__=='__main__':
    prepare(*map(int,sys.argv[1:]))
