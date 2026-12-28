"""Seal one local F200B checkpoint against the original operating limits and frozen feedback."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE),str(HERE.parent)]
import export_pt_to_onnx as ex
import export_residual
from precision_export import AccurateLinear
from restore_probe import restore
# The evaluator has a separate simulation package. Recover the learner from its pinned tree.
sys.path[:] = [s for s in sys.path if s!=str(HERE.parent)]


def read(p):
    return json.loads(p.read_bytes())


def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export(pt,model):
    ex.PUBLIC_ENV_YAML = Path.home()/'g1-local-eval/models/public_stair/params/env.yaml'
    assert sha(ex.PUBLIC_ENV_YAML)==ex.PUBLIC_ENV_YAML_SHA256
    base = ex.StairMeanPolicy
    try:
        ex.export_checkpoint(pt,model)
    except (ValueError,RuntimeError,AssertionError) as err:
        if 'parity check failed' not in str(err):
            raise
        class Accurate(base):
            def __init__(self):
                super().__init__()
                for i,k in enumerate(self.actor):
                    if isinstance(k,torch.nn.Linear):
                        self.actor[i] = AccurateLinear(k.in_features,k.out_features)
        ex.StairMeanPolicy = Accurate
        try:
            ex.export_checkpoint(pt,model)
        finally:
            ex.StairMeanPolicy = base
        info = read(model/'export.json')
        info['actor_accumulation'] = 'fp64 GEMM, fp32 activation, fp32 original reference'
        net = base().eval()
        net.load_state_dict(ex._load_checkpoint(pt)['mean_policy'])
        info['parity'] = ex._verify_parity(net,model/'exported/0-depth_encoder.onnx',model/'exported/actor.onnx')
        save(model/'export.json',info)
    return read(model/'export.json')


def prepare(root,n,folder):
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    original = Path('pilots/gpu1_physxfit_200')
    previous = original/original.name
    path = root/f'update-{346+n:06}.pt'
    side = read(path.with_suffix('.json'))
    digest = sha(path)
    assert digest==side['checkpoint_sha256']==path.with_suffix('.sha256').read_text().split()[0]
    assert side['update']==346+n and side['local_update']==n and side['run_id']=='local-f200b'
    assert side['feedback_sha256']==sha(previous/'feedback.onnx')
    assert side['original_checkpoint']==read(previous/'residual.json')['base']
    assert sha(original/'after1/hardware.json')==sha(Path('boundary/gpu1_u1250/after1/hardware.json'))
    after = folder/'after1'
    after.mkdir(exist_ok=True,parents=True)
    pt = after/path.name
    for ext in ('.pt','.json','.sha256'):
        source = path.with_suffix(ext)
        dest = pt.with_suffix(ext)
        if not dest.exists():
            shutil.copyfile(source,dest)
        assert sha(dest)==sha(source)
    shutil.copyfile(original/'after1/hardware.json',after/'hardware.json')
    recovery = restore(Path('physx/code'),folder)
    assert recovery['files']==299 and recovery['checkpoint']==digest
    assert sorted(g['step'] for g in recovery['groups'].values())==[6880+20*n,6880+20*n,6920+20*n]
    model = folder/folder.name
    info = export(pt,model)
    assert info['sha256']==digest and info['update']==side['update']
    recipe = read(previous/'residual.json')
    assert recipe['code']==sha(HERE/'residual.py') and recipe['step']==200
    recipe.update(base=digest,local_update=n,frozen_feedback_recipe=sha(previous/'residual.json'))
    save(model/'residual.json',recipe)
    shutil.copyfile(previous/'action_bounds.json',model/'action_bounds.json')
    export_residual.build(folder,frozen=previous/'feedback.onnx')
    feedback = read(model/'feedback.json')
    assert feedback['feedback_sha256']==side['feedback_sha256']==sha(model/'feedback.onnx')
    identity = dict(model_name=folder.name,update=side['update'],local_update=n,
                    pt_sha256=sha(model/'residual.json'),base_pt_sha256=digest,category='NEW_RUN',
                    identity='residual.json SHA256',onnx_parity_e2e_max_abs_diff=info['parity']['end_to_end_max_abs_diff'])
    save(model/'meta.json',identity)
    save(folder/'checkpoint.json',dict(**identity,restore=recovery,parity=info['parity'],feedback=feedback))


if __name__=='__main__':
    prepare(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
