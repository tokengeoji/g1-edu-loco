"""Order loss of posture, nonfoot loads and limit breaches from fixed PhysX panels."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0])+1 if hits.size else len(mask)+1


def events(d):
    meta = read(d/'meta.json')
    result = read(d/'verified.json')
    data = defaultdict(list)
    for name, value in sorted(read(d/'summary.json')['archives'].items()):
        p = d/name
        assert p.parent == d and hashlib.sha256(p.read_bytes()).hexdigest() == value
        with np.load(p, allow_pickle=False) as f:
            for k in ('torso_pose','tick','pitch','contact','active','reason','level'):
                data[k].append(f[k])
    arr = {k:np.concatenate(v) for k,v in data.items()}
    assert np.array_equal(arr['tick'], np.arange(1,len(arr['tick'])+1))
    assert meta['dt'] == .005 and meta['substeps'] == 4 and not result['lag']
    for col, row in enumerate(result['episodes']):
        n = row['ticks']
        assert n == arr['active'][:,col].sum() and row['id'] == meta['indices'][col]
        p = arr['torso_pose'][:n,col]
        assert len(meta['boxes']) == 2 and row['id'].startswith(('UP_', 'DOWN_')[col%2])
        boxes = meta['boxes'][col%2]
        edges = [b['pos'][0]+b['size'][0] for b in boxes]
        height = np.array([b['pos'][2]+b['size'][2] for b in boxes])
        assert len(boxes) == 12 and not meta['elevation'][col]
        idx = np.minimum(len(boxes)-1, np.searchsorted(edges, p[:,0].astype(float), side='right'))
        h = height[idx]
        up = 1.-2.*(p[:,4:6]**2).sum(1)
        low = p[:,2] < h+.40
        tilt = up < .50
        fall = row['reason'] == 'fall'
        assert fall == (arr['reason'][n-1,col] == 3)
        assert not (low[:-1] | tilt[:-1]).any()
        if fall:
            assert low[-1] or tilt[-1]
        # Only replace the last tick's support height to audit a discrete transition.
        jump = (fall and not tilt[-1] and h[-1]>h[-2]+.1 and p[-1,2]>=h[-2]+.40)
        body = arr['contact']
        b = body[(body[:,1]==col) & (body[:,2]>=2) & (body[:,5]>0)]
        hit = int(np.min(b[:,0])) if b.size else n+1
        assert hit == (row['first'][0] if row['first'] else n+1)
        pitch = first(arr['pitch'][:n,col].any(1))
        earliest = min(hit, pitch)
        assert row['contact'] == (earliest<=n)
        signs = {'contact':earliest}
        axes = row['axis']
        for cat, name in (('edu','waist_pitch_joint'),('edu','left_ankle_pitch_joint'),
                          ('speed','left_knee_joint')):
            signs[name] = axes[cat].get(name, [0,0,n+1])[2]
        signs['limit'] = min([n+1]+[v[2] for axis in axes.values() for v in axis.values()])
        groups = {'contact':earliest, 'limit':signs['limit'], 'posture':first(up<.8)}
        top = min(groups.values())
        cause = '+'.join(k for k,v in groups.items() if v==top) if top<=n else 'none'
        yield dict(direction=row['id'].split('_')[0], number=row['id'], fall=fall,
                   reason=row['reason'], height=bool(low[-1]), tilt=bool(tilt[-1]),
                   jump=bool(jump), order=cause, post=groups['posture'], marks=signs,
                   levels=arr['level'][:n,col], ticks=n)


def panel(paths):
    rows = [v for d in paths for v in events(d)]
    assert len(rows) == 200 and {v['number'] for v in rows} == {
        f'{side}_{k:03d}' for side in ('UP','DOWN') for k in range(1,101)}
    result = {}
    for side in ('UP','DOWN'):
        all_rows = [v for v in rows if v['direction']==side]
        falls = [v for v in all_rows if v['fall']]
        table = dict(total=len(all_rows),falls=len(falls),height_only=sum(v['height'] and not v['tilt'] for v in falls),
                     tilt_only=sum(v['tilt'] and not v['height'] for v in falls),
                     both=sum(v['tilt'] and v['height'] for v in falls),
                     last_height_jump=sum(v['jump'] for v in falls),
                     order=dict(Counter(v['order'] for v in falls)), timing={})
        for name in all_rows[0]['marks']:
            exposed = [v for v in falls if v['marks'][name]<=v['ticks']]
            delta = [5*(v['ticks']-v['marks'][name]) for v in exposed]
            levels = [int(v['levels'][v['marks'][name]-2]) if v['marks'][name]>1 else 0 for v in exposed]
            table['timing'][name] = dict(episodes=sum(v['marks'][name]<=v['ticks'] for v in all_rows),
                in_falls=len(exposed), before_posture=sum(v['marks'][name]<v['post'] for v in exposed),
                tied_posture=sum(v['marks'][name]==v['post'] for v in exposed),
                posture_already_low=sum(v['marks'][name]>v['post'] for v in exposed),
                fall_lead_ms_median=float(np.median(delta)) if delta else None,
                levels_before=[levels.count(k) for k in range(11)])
        result[side] = table
    return result


if __name__=='__main__':
    print(json.dumps(panel([Path(p) for p in sys.argv[1:]]), indent=2, allow_nan=False))
