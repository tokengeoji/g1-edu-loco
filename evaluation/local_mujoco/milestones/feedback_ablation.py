"""Create evaluation-only copies for isolated G1 comparisons. No changes to trainers."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_residual import build


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def prepare(key):
    base = Path('pilots/gpu1_f200b_6500')
    donor = base/base.name
    assert key in ('b6500_raw', 'b6500_clip', 'u1528_f200')
    orig = Path('boundary/gpu1_u1528') if key.startswith('u') else base
    dest = Path('pilots')/('gpu1_check_'+key)
    src, out = orig/orig.name, dest/dest.name
    assert sha(orig/'after1/hardware.json') == sha(base/'after1/hardware.json')
    assert sha(src/'params/env.yaml') == sha(donor/'params/env.yaml')
    meta = load(src/'meta.json')
    parent = load(src/'export.json')['sha256']
    pt, = (orig/'after1').glob('*.pt')
    assert sha(pt)==parent==meta.get('base_pt_sha256',meta['pt_sha256'])
    assert sha(donor/'residual.json')==load(donor/'meta.json')['pt_sha256']
    out.mkdir(parents=True,exist_ok=True)
    (dest/'after1').mkdir(exist_ok=True)
    assert not (dest/'trials.jsonl').exists() and not (dest/'ready').exists()
    shutil.copy2(orig/'after1/hardware.json',dest/'after1/hardware.json')
    files = ['params/env.yaml', 'exported/actor.onnx','exported/0-depth_encoder.onnx','export.json']
    for k in files:
        (out/k).parent.mkdir(exist_ok=True)
        shutil.copy2(src/k,out/k)
        assert sha(out/k)==sha(src/k)
    rec = dict(model_name=dest.name,parent=orig.name,base_pt_sha256=parent,pt_sha256=parent,
               category='OFFLINE_ABLATION',variant=key,files={k:sha(out/k) for k in files})
    if key.endswith('_raw'):
        assert not (out/'residual.json').exists()
    else:
        recipe = load(donor/'residual.json')
        new = dict(base=parent,code=recipe['code'],action_projection=recipe['action_projection'],
                   theta=recipe['theta'] if key.endswith('_f200') else [0.]*42)
        assert sha(Path(__file__).with_name('residual.py'))==new['code']
        (out/'residual.json').write_text(json.dumps(new,indent=2)+'\n')
        shutil.copy2(donor/'action_bounds.json',out/'action_bounds.json')
        build(dest, frozen=donor/'feedback.onnx' if key.endswith('_f200') else None)
        rec.update(pt_sha256=sha(out/'residual.json'),feedback=load(out/'feedback.json'))
        if key.endswith('_f200'):
            assert sha(donor/'feedback.onnx')==sha(out/'feedback.onnx')
    (out/'meta.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':
    prepare(sys.argv[1])
