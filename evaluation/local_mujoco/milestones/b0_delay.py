"""Summarize a paired B0 delay replay after independent contact and actuator checks."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from delay_report import load, paired, read, sha
from verify_ticks import require


def accepted(folder, rows):
    geometry = read(folder / 'support_geometry.json')
    events = geometry['episodes']
    require(set(events) == {v['id'] for _, v in rows.values() if v['safe']}, 'safety keys')
    confirmed = {key for key, (_, v) in rows.items()
                 if (item := events.get(v['id'])) and item['geometry']
                 and not item['contact'] and item['landing']}
    for di in ('UP', 'DOWN'):
        count = sum(key[0] == di for key in confirmed)
        require(count == geometry['aggregate'][di]['confirmed'], 'contact audit')
    return confirmed


def final_tread(folder):
    import io
    import tarfile
    safe = {v['id']: v for (di,_),(_,v) in load(folder).items() if di=='DOWN' and v['safe']}
    lengths = Counter()
    with tarfile.open(folder/'traces.tar', 'r|*') as stream:
        for member in stream:
            key=Path(member.name).stem
            if key not in safe:
                continue
            ep=safe.pop(key)
            with np.load(io.BytesIO(stream.extractfile(member).read()),allow_pickle=False) as z:
                c=z['contact_extra']
                geom=z['geom_names'].tolist().index('iic_tread_10')
                bodies=z['body_names'].tolist()
                r=json.loads(str(z['record']))
            require(r['hz']==200 and ep['level']==10,'course')
            keep=(c[:,0]>ep['ticks'][8])&(c[:,2]==geom)&(c[:,3]>0)&(c[:,4]>=.95)
            edge=c[keep]
            require(len(edge)>0 and np.all((edge[:,5]>=3.61-1e-8)&(edge[:,5]<=3.9+1e-8)&(abs(edge[:,6])<=.65+1e-8)),'bounds')
            top=np.abs(edge[:,7]-edge[:,-1]*edge[:,4]/2)<1e-6
            def longest(contacts):
                best=0
                for side in ('left','right'):
                    f=contacts[contacts[:,1]==bodies.index(side+'_ankle_roll_link')]
                    load_n=np.bincount(f[:,0].astype(int), weights=f[:,10], minlength=r['steps']+1)
                    run=0
                    for ok in load_n>=.35*r['weight_n']:
                        run=run+1 if ok else 0
                        best=max(best,run)
                return best
            require(longest(edge)>=8,'10th vertical force')
            lengths[longest(edge[top])]+=1
    require(not safe,'missing trial')
    return dict(sorted(lengths.items()))


def compare(base):
    other = base.with_name(base.name + '_cmdlag')
    result = paired(base)
    for folder in (base, other):
        require(read(folder / 'verified.json')['verified'], 'tick verification')
    result['files'] = {}
    for f in ('exported/actor.onnx', 'exported/0-depth_encoder.onnx', 'feedback.onnx',
              'residual.json', 'params/env.yaml', 'action_bounds.json'):
        original = sha(base / base.name / f)
        require(original == sha(other / other.name / f), f)
        result['files'][f] = original
    for f in ('eng5_depth_hz_runner.py', 'eng5_judge.py', 'eng5_scene.py', 'residual.py'):
        require(sha(base / 'source' / f) == sha(other / 'source' / f), f)
    a, b = load(base), load(other)
    before, after = accepted(base, a), accepted(other, b)
    result['last_tread'] = {p.name:read(p/'last_tread.json')['aggregate'] for p in (base,other)}
    result['delayed_10th_top_longest_ticks'] = final_tread(other)
    result['ticks'] = read(other / 'verified.json')['physics_ticks']
    for di, data in result['directions'].items():
        keys = {key for key in a if key[0] == di}
        data['confirmed_pairs'] = dict(before=len(before & keys), after=len(after & keys),
                                       retained=len(before & after & keys),
                                       lost=len((before - after) & keys),
                                       gained=len((after - before) & keys))
        # Only count whole policy slots between two commands. The final slot
        # may be shortened by termination. Check each episode independently.
        spans = Counter()
        for key in keys:
            row = b[key][0]
            lag = np.asarray(row['control_delay_ticks'])
            durations = 4 + np.diff(lag)
            full = np.arange(1, len(lag))*4 + lag[1:] <= row['steps']
            spans.update(map(int, durations[full] * 5))
        data['command_duration_ms'] = dict(sorted(spans.items()))
        data['baseline_geometry'] = read(base / 'support_geometry.json')['aggregate'][di]
    return result


if __name__ == '__main__':
    print(json.dumps(compare(Path('pilots/gpu1_physxfit_200')), indent=2, allow_nan=False))
