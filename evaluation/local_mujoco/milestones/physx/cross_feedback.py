"""Swap only the trained Actor or only the depth encoder. Evaluation only."""
import os
from pathlib import Path
import shutil
import sys
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1])]
from adapt_export import ex, read, save, sha, export_residual
from adapt_parity import check
from cross_modules import cross


def parent(i):
    root = Path('pilots') / (f'gpu1_f200b_{i}' if i else 'gpu1_physxfit_200')
    src = root/root.name
    path = root/f'after1/update-{346+i:06}.pt' if i else Path(os.environ['G1_EARLY_UPDATE'])
    recipe = read(src/'residual.json')
    meta = read(src/'export.json')
    assert meta['sha256']==sha(path)==recipe['base']
    assert meta['update']==346+i
    if i:
        assert read(root/'checkpoint.json')['base_pt_sha256']==sha(path)
    assert read(src/'feedback.json')['recipe_sha256']==sha(src/'residual.json')
    assert all(sha(src/'exported'/f)==meta['files'][f] for f in ('actor.onnx','0-depth_encoder.onnx'))
    model = ex._load_checkpoint(path)['mean_policy']
    assert set(k.split('.')[0] for k in model)=={'actor','encoder'}
    return src,meta,model,None


def control_test(d,n,phase,variant):
    original,_,state,_=parent(n)
    src=d/d.name
    if phase=='prepare':
        assert not (d/'traces.tar').exists()
        shutil.copytree(original,src,dirs_exist_ok=True)
        (d/'after1').mkdir(exist_ok=True)
        shutil.copyfile(original.parent/'after1/hardware.json',d/'after1/hardware.json')
        meta=read(original/'meta.json')
        meta.update(model_name=d.name,feedback=read(src/'feedback.json'),parent_model=original.name)
        if variant=='slew':
            meta.update(category='OFFLINE_RATE_CHECK',target_limiter='position-and-slew')
        else:
            meta.update(category='OFFLINE_STARTUP_CHECK',startup='median-three-exposures')
            if variant=='reserve':
                meta.update(category='OFFLINE_PD_ISSUE',target_limiter='pd-at-issue',
                            position_noise_rad=.01,velocity_noise_rad_s=.5)
        save(src/'meta.json',meta)
        save(d/'checkpoint.json',meta)
    elif phase=='check':
        for name in ('exported/0-depth_encoder.onnx','exported/actor.onnx','feedback.onnx','residual.json',
                     'export.json','params/env.yaml','../after1/hardware.json'):
            assert sha(src/name)==sha(original/name)
        net=ex.StairMeanPolicy().eval()
        net.load_state_dict(state)
        check(d,net)
    else:
        raise ValueError(phase)


def run(d,n,variant,phase):
    torch.set_num_threads(1)
    assert n>=0 and n%50==0 and d==Path(f'pilots/gpu1_f200b_{n}_{variant}')
    if variant in ('slew','first3','reserve'):
        return control_test(d,n,phase,variant)
    assert n>=50 and variant in {'actor','encoder'}
    parents = {i:parent(i) for i in [0,n]}
    a,e = (n,0) if variant=='actor' else (0,n)
    orig,new = parents[0][0],parents[n][0]
    src = d/d.name
    for name in ('feedback.onnx','action_bounds.json','params/env.yaml','../after1/hardware.json'):
        assert sha(orig/name)==sha(new/name)
    recipe = read(orig/'residual.json')
    assert read(new/'residual.json')['theta']==recipe['theta']
    assert sha(orig/'residual.json')==read(new/'residual.json')['frozen_feedback_recipe']
    if phase=='prepare':
        meta = cross(a,e,parents,ex,name=d.name)
        after = d/'after1'
        after.mkdir(exist_ok=True)
        shutil.copyfile(orig.parent/'after1/hardware.json',after/'hardware.json')
        shutil.copyfile(orig/'action_bounds.json',src/'action_bounds.json')
        recipe.update(base=meta['module_pair_sha256'],trained_module=variant,
                      source_n=n,frozen_feedback_recipe=sha(orig/'residual.json'))
        save(src/'residual.json',recipe)
        export_residual.build(d,frozen=orig/'feedback.onnx')
        assert sha(src/'feedback.onnx')==sha(orig/'feedback.onnx')
        meta.update(base_pt_sha256=meta['module_pair_sha256'],identity='module pair and frozen recipe',
                    pt_sha256=sha(src/'residual.json'),feedback=read(src/'feedback.json'))
        save(src/'meta.json',meta)
        save(d/'checkpoint.json',meta)
    elif phase=='check':
        assert read(src/'export.json')['parents']==dict(actor=parents[a][1]['sha256'],
                                                       encoder=parents[e][1]['sha256'])
        net = ex.StairMeanPolicy().eval()
        net.load_state_dict({k:parents[a if k.startswith('actor.') else e][2][k] for k in parents[0][2]})
        check(d,net)
    else:
        raise ValueError(phase)


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
