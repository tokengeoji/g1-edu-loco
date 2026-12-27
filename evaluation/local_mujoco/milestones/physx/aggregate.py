"""Combine tick-verified PhysX batches with an exactly matched fixed MuJoCo panel."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from impact import summary as impact_summary


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def physx_group(paths, model, count, include_impact=False):
    # Every fixed start must be present once. Training lanes and smoke tests are separate.
    names = {f'{d}_{k:03d}' for d in ('UP', 'DOWN') for k in range(1,count+1)}
    expected = load(Path('boundary/gpu1_u1000/after1/hardware.json'))
    starts = {v['episode_id']:v for v in load(Path('source/matrix_50.json'))['episodes']}
    episodes = {}
    report = {}
    for path in paths:
        p = load(path/'verified.json')
        m = load(path/'meta.json')
        assert not p['rtx'] and not p['lag'] and p['model']==m['model']==model
        reference = set(expected) - {'position_trip_immediate_excess_rad','depth_hz','action_delay_ms',
            'physics_hz','policy_hz','torque_speed_limit_ticks','target','position_limit_ticks','position_trip_urdf_bounds_rad'}
        assert len(reference)==20 and m['robot']=={k:expected[k] for k in reference}
        assert m['substeps']==4 and m['dt']==.005
        graphs=load(path/'summary.json')['graphs']
        folder=Path('pilots')/model/model
        files=['exported/0-depth_encoder.onnx','exported/actor.onnx']
        if (folder/'feedback.onnx').exists(): files.append('feedback.onnx')
        assert graphs=={f:digest(folder/f) for f in files}
        assert [v['id'] for v in p['episodes']]==m['indices']
        assert all(abs(v-33.34114)<1.e-4 for v in m['mass'])
        assert sum(v['ticks'] for v in p['episodes'])==p['ticks']
        for i,v in enumerate(p['episodes']):
            pt=starts[v['id']]
            assert abs(m['root'][i][0]-pt['initial_pelvis_x_m'])<1.e-5
            assert abs(m['root'][i][1]-m['lanes'][i]-pt['initial_y_m'])<1.e-5
            assert v['id'] in names and v['id'] not in episodes
            episodes[v['id']]=v
    assert set(episodes)==names
    for d in ('UP','DOWN'):
        e=[v for k,v in episodes.items() if k.startswith(d+'_')]
        table=dict(counts=[len(e),sum(v['reason']=='complete' for v in e),sum(v['safe'] for v in e)],
                   ticks=sum(v['ticks'] for v in e),contacts=sum(v['contact'] for v in e),
                   flat=sum(v['flat'] for v in e),no_excess=sum(not any(v['axis'].values()) for v in e),
                   treads=[sum(v['strict_steps']>=i for v in e) for i in range(1,11)],
                   outcomes=dict(Counter(v['reason'] for v in e)),mixed=sum(bool(v['mixed']) for v in e),
                   joint={name:dict(Counter(j for v in e for j in v['axis'][name])) for name in ('urdf','edu','speed','torque')},
                   pitch=sum(any(v['pitch_ticks']) for v in e),body=dict(Counter(j for v in e for j in v['force_contacts'])),
                   first={},mean_forward_mps=float(np.mean([v['forward'] for v in e if v['forward'] is not None])))
        for side in ('L','R',''):
            g=[v for v in e if v['seq'][:1]==side]
            table['first'][side]=[len(g),sum(v['reason']=='complete' for v in g),sum(v['safe'] for v in g)]
        table['distance']={}
        for k in range(40,70,5):
            subset=[v for v in e if k/100<=starts[v['id']]['dist_to_first_step_m']<(k+5)/100
                    or (k==65 and starts[v['id']]['dist_to_first_step_m']==.7)]
            table['distance'][f'{k}-{k+5}']={side:[len(g),sum(v['reason']=='complete' for v in g),sum(v['safe'] for v in g)]
                for side in ('L','R','') for g in [[v for v in subset if v['seq'][:1]==side]]}
        assert sum(item[0] for b in table['distance'].values() for item in b.values())==count
        report[d]=table
    if include_impact:
        report['impact']=impact_summary(paths)
    return report


def matched(model, kinds):
    directory=Path('pilots')/model
    files=['exported/actor.onnx','exported/0-depth_encoder.onnx','feedback.onnx','residual.json']
    root={k:digest(directory/model/k) for k in files}
    report={'model':model,'sha256':root,'matrix':digest(Path('source/matrix_50.json')),'mujoco':{}}
    for kind in kinds:
        name=model if kind=='official' else model+'_usd_'+kind
        d=directory.parent/name
        assert {k:digest(d/name/k) for k in files}==root
        assert digest(d/'source/matrix_50.json')==report['matrix']
        assert load(d/'verified.json')['episodes']==200
        p=load(d/'summary.json')
        report['mujoco'][kind]={w:{k:v[k] for k in ('counts','contacts','treads','first','outcomes')} for w,v in p.items()}
        assert all(v['counts'][0]==100 for v in p.values())
    return report


def baseline():
    root=Path('physx')
    model='gpu1_projected_200'
    report=matched(model, ['official','outer','shin','tip','both'])
    paths=[root/('fixed12_'+model),*sorted(root.glob('proj[0-9][0-9]'))]
    report['physx']=physx_group(paths,model,100,True)
    report['screen_first12']={m:physx_group([root/('fixed12_'+m)],m,12) for m in
                              ('gpu1_u346',model,'gpu1_roll_4_0_300')}
    return report


if __name__=='__main__':
    output=baseline()
    Path(sys.argv[1]).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    for k,v in output['mujoco'].items():
        print(k,v['UP']['counts'],v['DOWN']['counts'])
    for d in ('UP','DOWN'):
        print(d,output['physx'][d])
