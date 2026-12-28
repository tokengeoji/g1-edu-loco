"""Independent support checks on geometry and signed vertical force at 10 actual treads."""
import io
import json
from pathlib import Path
import sys
import tarfile
from collections import Counter

import numpy as np
from verify_ticks import require


def contiguous_start(load, threshold, width):
    # Rolling counts over all possible same-foot support windows.
    held = np.vstack((np.zeros((1,2), dtype=int), np.cumsum(load >= threshold, axis=0)))
    ticks, sides = np.where(held[width:] - held[:-width] == width)
    return (int(ticks[0]), int(sides[0])) if len(ticks) else (None,None)


def validate(z):
    r = json.loads(str(z['record']))
    require((r['n'], r['rise'], r['go']) == (10,.18,.29), 'terrain')
    hz = r['hz']
    width = round(.04*hz)
    threshold = r['weight_n']*.35
    geoms = z['geom_names'].tolist()
    bodies = z['body_names'].tolist()
    feet = np.full(len(bodies), -1)
    for j, side in enumerate(('left','right')):
        feet[bodies.index(side+'_ankle_roll_link')] = j
    c = z['contact_extra']
    p = z['pose']
    side = feet[c[:,1].astype(int)]
    body = (side < 0)
    ok = (side >= 0) & (c[:,3]>0) & (c[:,4] >= .95)
    t = c[:,0].astype(int)-1
    loads = np.zeros((len(p),11,2))
    for i in range(11):
        if i==10:
            geom, lo, hi = 'iic_landing', 3.9, 6.4
        else:
            geom, lo, hi = 'iic_tread_'+str(i+1), 1.+.29*i, 1.+.29*(i+1)
        level = min(10, i+1)
        z_top = .18*(level if r['di']=='UP' else 10-level)
        mask = ok & (c[:,2]==geoms.index(geom)) & (c[:,5]>=lo-1e-8) & (c[:,5]<=hi+1e-8)
        # c.pos is the midpoint of two surfaces. Exclude rounded edge contacts.
        mask &= (abs(c[:,6])<=.65+1e-8) & (abs(c[:,7]-.5*c[:,-1]*c[:,4]-z_top)<1e-6)
        np.add.at(loads[:,i],(t[mask],side[mask]),c[mask,10])
    index = 0
    starts, supports, strength = [], [], []
    for i in range(10):
        first, foot = contiguous_start(loads[index:,i],threshold,width)
        if first is None:
            break
        start = index+first
        index = start+width
        starts.append(start)
        supports.append('LR'[foot])
        strength.append(float(min(loads[start:index,i,foot])/r['weight_n']))
    # Use the original arrival or a later, independently located one.
    start_at = max(index-1,round(r['arrive']*hz)-1)
    arrivals = np.flatnonzero((p[start_at:,0]>=3.9)&(loads[start_at:,10].max(1)>=.1*r['weight_n']))
    landing = False
    advance, min_up = None, None
    if len(arrivals):
        a = start_at + int(arrivals[0])
        walk = p[a:,0]
        advance = float(walk[-1]-walk[0])
        min_up = float(np.min(p[a:,3]))
        stride = round(.2*hz)
        flat = loads[a:,10] >= threshold
        held = np.vstack((np.zeros((1,2)),np.cumsum(flat,axis=0)))
        landing = bool(len(walk)>stride and np.all(np.any(held[width:]-held[:-width]==width,axis=0))
                       and advance>=1. and min_up>=.8 and np.all(walk[stride:]>walk[:-stride])
                       and max(loads[-1,10])>=.1*r['weight_n'])
    return dict(geometry=len(starts)==10, level=len(starts), foot=''.join(supports),
                contact=bool(np.any(body)), landing=landing, distance=advance,
                minimum_force=min(strength,default=None), minimum_up=min_up)


def analyze(d):
    records = {a['id']:a for a in map(json.loads,open(d/'details.jsonl')) if a['safe']}
    stats = {side:Counter(tested=0,geometry_failed=0,extra_contact=0,flat_failed=0,confirmed=0)
             for side in ('UP','DOWN')}
    data = {}
    with tarfile.open(d/'traces.tar','r|*') as archive:
        for m in archive:
            key = Path(m.name).stem
            if not m.name.endswith('.npz') or key not in records:
                continue
            with np.load(io.BytesIO(archive.extractfile(m).read()),allow_pickle=False) as z:
                a = validate(z)
            data[key] = a
            v = stats[records.pop(key)['di']]
            v['tested'] += 1
            v['geometry_failed'] += not a['geometry']
            v['extra_contact'] += a['contact']
            v['flat_failed'] += not a['landing']
            v['confirmed'] += bool(a['geometry'] and a['landing'] and not a['contact'])
    require(not records, 'missing trajectory')
    (d/'support_geometry.json').write_text(json.dumps(dict(aggregate=stats,episodes=data),allow_nan=False))
    print(d.name, {k:dict(v) for k,v in stats.items()},flush=True)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        analyze(Path(arg))
