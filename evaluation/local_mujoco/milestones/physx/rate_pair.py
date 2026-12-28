"""Compare frozen controller responses at the same starts, with one preprocessing change."""
from pathlib import Path
import hashlib
import json
import sys
import io
import tarfile

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cap_report import compare,quality
from refinement_report import evaluation,read


def changes(d):
    manifest={x['id']:x['sha256'] for x in map(json.loads,(d/'trials.jsonl').read_text().splitlines())}
    groups={'UP':[],'DOWN':[]}
    with tarfile.open(d/'traces.tar','r|*')as arc:
        for f in arc:
            if not f.name.endswith('.npz'):
                continue
            key=Path(f.name).stem
            buf=arc.extractfile(f).read()
            assert hashlib.sha256(buf).hexdigest()==manifest.pop(key)
            with np.load(io.BytesIO(buf))as z:
                meta=json.loads(str(z['record']))
                assert meta['target_limiter']=='position-and-slew' and meta['hz']==200
                u=z['control']
                lo,hi,velocity=z['bounds'][2:5]
                actual=z['rate_targets']
                np.testing.assert_array_equal(actual[1:],
                    np.clip(np.clip(u[:,7:36],actual[:-1]-velocity*.02,actual[:-1]+velocity*.02),lo,hi))
                change=abs(actual[1:]-np.clip(u[:,7:36],lo,hi))
                groups[meta['di']].append((u[:,1]>0,change))
                axes=z['joint_names'].tolist()
    assert not manifest
    def group(rows):
        assert len(rows)==100
        use,change=[np.concatenate(z) for z in zip(*rows)]
        flags=change>1.e-8
        walk=flags[use]
        first=[int(j[0])for _,x in rows if (j:=np.flatnonzero((x>1.e-8).any(1))).size]
        return dict(standing=int(flags[~use].any(1).sum()),walking=int(walk.any(1).sum()),
            commands=len(walk),affected_episodes=len(first),median_first_s=float(np.median(first)*.02)if first else None,
            peak_rad=change[use].max().item(),by_axis=dict(zip(axes,walk.sum(0).tolist())))
    return {s:group(v)for s,v in groups.items()}


def compare_one(n,mode='slew'):
    assert mode in ('slew','first3','reserve')
    here=Path('pilots')/f'gpu1_f200b_{n}_{mode}'
    parent=Path('pilots')/(f'gpu1_f200b_{n}' if n else 'gpu1_physxfit_200')
    assert read(here/'checkpoint.json')['parent_model']==parent.name
    if mode=='reserve':
        parent=Path('pilots')/f'gpu1_f200b_{n}_first3'
        assert read(here/'checkpoint.json')['target_limiter']=='pd-at-issue'
        assert (here/'source/startup_frames.py').read_bytes()==(parent/'source/startup_frames.py').read_bytes()
    for k in ['feedback.onnx','exported/actor.onnx','exported/0-depth_encoder.onnx','residual.json','params/env.yaml']:
        assert (here/here.name/k).read_bytes()==(parent/parent.name/k).read_bytes()
    assert (here/'source/matrix_50.json').read_bytes()==(parent/'source/matrix_50.json').read_bytes()
    def starts(folder):
        return {(r['di'],r['index']):(r['dist'],r['y'])for r in map(json.loads,(folder/'details.jsonl').read_text().splitlines())}
    assert starts(here)==starts(parent)
    assert (here/'after1/hardware.json').read_bytes()==(parent/'after1/hardware.json').read_bytes()
    identity=read(here/here.name/'residual.json')['training_checkpoint']
    val=evaluation(here.name,parent.name,identity)
    val.update(paired=compare(parent,here),quality=quality(here),before=quality(parent),
            probes=read(here/'on_policy_inputs.json'),
            physical=read(Path('reports')/(here.name+'_phase.json')))
    if mode=='slew':
        val['trajectory']=changes(here)
    else:
        assert read(here/'checkpoint.json')['startup']=='median-three-exposures'
        val['startup']='median-three-exposures'
    return val


if __name__=='__main__':
    n=int(sys.argv[1])
    mode=sys.argv[2] if len(sys.argv)>2 else 'slew'
    out=compare_one(n,mode)
    for d in ['UP','DOWN']:
        print(n,d,out['previous_counts'][d],out['fixed'][d]['counts'],out['before'][d]['confirmed'],
            out['quality'][d]['confirmed'],out['paired'][d]['confirmed'],
            out['trajectory'][d]['walking'] if mode=='slew' else mode,
            out['trajectory'][d]['commands'] if mode=='slew' else '')
    Path(f'reports/gpu1_f200b_{n}_{mode}_pair.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
