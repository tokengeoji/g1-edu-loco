"""Compare matched ascents at the same command time, without assigning a cause."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stream(paths):
    for d in paths:
        meta, summary, verified = [read(d/n) for n in ('meta.json','summary.json','verified.json')]
        assert not summary['lag'] and not verified['rtx'] and meta['dt']==.005 and meta['substeps']==4
        assert verified['episodes'][0]['id']==meta['indices'][0]
        actors = np.asarray(meta['robot']['actor_indices'])
        assert sorted(actors)==list(range(29))
        fields = ('q','torso_pose','foot_pose','root','ctrl_action','ctrl_applied_target','ctrl_tick','active')
        raw={k:[] for k in fields}
        for name,h in sorted(summary['archives'].items()):
            assert sha(d/name)==h
            with np.load(d/name,allow_pickle=False) as z:
                for k in fields:
                    raw[k].append(z[k])
        raw={k:np.concatenate(v) for k,v in raw.items()}
        assert np.array_equal(raw['ctrl_tick'],np.arange(0,len(raw['q']),4))
        for j,verdict in enumerate(verified['episodes']):
            if not verdict['id'].startswith('UP_'):
                continue
            assert meta['indices'][j]==verdict['id']
            assert raw['active'][:,j].sum()==verdict['ticks']
            idx = int(verdict['id'].split('_')[1])
            yield idx,verdict,meta,j,actors,raw,summary['graphs']


def intervals(values):
    q=np.percentile(values,[10,50,90],axis=0)
    return [round(float(x),7) for x in q]


def evaluate(model, paths):
    folder=Path('pilots')/model
    starts=read(Path('source/matrix_50.json'))['episodes']
    starts={v['index']:v for v in starts if v['direction']=='UP'}
    assert sha(folder/'source/matrix_50.json')==sha(Path('source/matrix_50.json'))
    detail={v['index']:v for v in map(json.loads,open(folder/'details.jsonl')) if v['di']=='UP'}
    source={v['index']:v for v in map(json.loads,open(folder/'trials.jsonl')) if v['di']=='UP'}
    graph=sha(folder/model/'feedback.onnx')
    proof=read(folder/'verified.json')
    assert proof['episodes']==200 and proof['verified']
    pairs=[]
    time={}
    for idx,px,meta,j,actors,raw,hashes in stream(paths):
        assert hashes['feedback.onnx']==graph
        assert all(hashes[k]==sha(folder/model/k) for k in ('exported/actor.onnx','exported/0-depth_encoder.onnx'))
        mj=detail[idx]
        dist=starts[idx]['dist_to_first_step_m']
        assert dist==mj['dist']==source[idx]['dist']
        assert abs(meta['root'][j][0]-(1.-dist))<1.e-5
        assert abs(meta['root'][j][1]-meta['lanes'][j]-mj['y'])<1.e-5
        pairs.append((idx,dist,px['safe'],mj['safe'],px['seq'][:1],mj['seq'][:1]))
        trace=Path('paired/analysis')/model/f'{idx:03d}.npz'
        with np.load(trace,allow_pickle=False) as z:
            assert str(z['sha'])==source[idx]['sha256']
            ctrl=z['control']
            assert len(z['q'])==source[idx]['steps'] and len(ctrl)==source[idx]['frames']
            # Action at time zero. Kinematics at the end of the corresponding first physics tick.
            lo,hi=z['bounds'][2:4]
            q=z['q']
            pose=z['pose']
            root=z['root']
            for t in [0,25,50,75,100,125,150,175,200,250,300,350]:
                k=4*t
                if k>=min(px['ticks'],len(q)) or not np.isfinite(pose[k]).all():
                    continue
                assert ctrl[t,0]==t and ctrl[t,1]==(.5 if t>=50 else 0.)
                delta=raw['q'][k,j]-q[k,actors]
                target=np.clip(ctrl[t,-58:-29],lo,hi)[actors]
                act=raw['ctrl_action'][t,j]-ctrl[t,-29:]
                command=raw['ctrl_applied_target'][t,j]-target
                body=raw['torso_pose'][k,j]
                feet=raw['foot_pose'][k,j,:,:3]
                mfoot=pose[k,4:10].reshape(2,3)
                offsets=dict(action_rmse=float(np.sqrt(np.square(act).mean())),
                             target_max_rad=float(abs(command).max()),q_max_rad=float(abs(delta).max()),
                             torso_x_mm=1000*(body[0]-pose[k,0]),torso_z_mm=1000*(body[2]-pose[k,2]),
                             root_z_mm=1000*(raw['root'][k,j,2]-root[k,2]),
                             foot_x_max_mm=1000*float(abs(feet[:,0]-mfoot[:,0]).max()),
                             foot_z_mm=1000*float((feet[:,2]-mfoot[:,2]).mean()))
                time.setdefault(t,[]).append(offsets)
    assert sorted(v[0] for v in pairs)==list(range(1,101))
    distances={}
    for low in range(40,70,5):
        group=[v for v in pairs if low/100<=v[1]<(low+5)/100 or (low==65 and v[1]==.70)]
        distances[str(low)]=dict(n=len(group),physx=sum(v[2] for v in group),
            mujoco=sum(v[3] for v in group),both=sum(v[2] and v[3] for v in group),
            first_foot=dict(Counter((v[4] or '-')+(v[5] or '-') for v in group)))
    assert sum(v['n'] for v in distances.values())==100
    return dict(graph=graph,distances=distances,first_foot_changed=sum(v[4]!=v[5] for v in pairs),
                intervals=[10,50,90],signed_difference='PhysX minus MuJoCo',
                ms={str(20*t):dict(n=len(v),**{k:intervals([a[k] for a in v]) for k in v[0]}) for t,v in time.items()})


if __name__=='__main__':
    result={}
    import sys
    tests=[('checkr400_', 'gpu1_roll_4_0_400'),('checkf50_','gpu1_physxfit_50')]
    if len(sys.argv)>1:
        boundaries=list(map(int,sys.argv[1:]))
        assert all(v>0 and v%50==0 for v in boundaries)
        tests=[(f'checkf{n}_',f'gpu1_physxfit_{n}') for n in boundaries]
    for tag,model in tests:
        result[model]=evaluate(model,sorted(Path('physx').glob(tag+'[0-9]*')))
    print(json.dumps(result,allow_nan=False,indent=2))
