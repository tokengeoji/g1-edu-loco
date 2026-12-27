"""Audit the 10th downward tread separately from the coplanar landing."""
from pathlib import Path
from collections import Counter
import io
import sys
import json
import tarfile

import numpy as np
from verify_ticks import require


def evaluate(z, row, check):
    r = json.loads(str(z['record']))
    body = z['body_names'].tolist()
    terrain = z['geom_names'].tolist()
    c = z['contact_extra']
    require(row['safe'] and r['di']=='DOWN' and r['n']==10, 'case')
    t1 = row['ticks'][-1]
    duration = round(r['hz']*.04)
    foot = row['seq'][-1]
    require(foot in ('L','R','B'), 'last support')
    bodies = [body.index(k+'_ankle_roll_link') for k in ('left','right')]
    selected = (c[:,0]>t1-duration) & (c[:,0]<=t1) & (c[:,3]>0) & (c[:,4]>=.95)
    m = c[selected]
    start = t1-duration+1
    for b in bodies:
        if (foot=='L' and b!=bodies[0]) or (foot=='R' and b!=bodies[1]):
            continue
        end = m[(m[:,1]==b)&(m[:,2]==terrain.index('iic_tread_10'))]
        step = (end[:,0]-start).astype(int)
        force = np.bincount(step,weights=end[:,3],minlength=duration)
        if np.min(force) >= .35*r['weight_n'] - 1e-9:
            break
    else:
        raise AssertionError('same foot not found')
    ext = m[(m[:,1]==b)&(m[:,2]==terrain.index('iic_landing'))]
    flat = np.bincount((ext[:,0]-start).astype(int),weights=ext[:,3],minlength=duration)
    zforce = np.bincount(step,weights=end[:,10],minlength=duration)
    inside = (end[:,5]>=3.61-1e-8) & (end[:,5]<=3.9+1e-8) & (np.abs(end[:,6])<=.65+1e-8)
    valid = inside & (np.abs(end[:,7]-.5*end[:,-1]*end[:,4])<1e-6)
    zvalid = np.bincount(step[valid],weights=end[valid,10],minlength=duration)
    capped = (np.abs(end[:,-1]+.005)<1.e-8) & (end[:,4]>.999999) & (end[:,7]<-.002501)
    weight = r['weight_n']
    return dict(id=row['id'], foot=foot, simultaneous_ticks=int(np.sum(flat>0)),
                simultaneous_load_ticks=int(np.sum(flat>=.35*weight)),
                min_normal_bw=float(np.min(force)/weight), min_vertical_bw=float(np.min(zforce)/weight),
                min_reconstructed_bw=float(np.min(zvalid)/weight),
                max_vertical_bw=float(np.max(zforce)/weight),
                capped_ticks=int(len(np.unique(step[capped]))), outside_rows=int(np.sum(~inside)),
                minimum_x=float(end[:,5].min()), maximum_x=float(end[:,5].max()),
                lowest_point_mm=float(1000*end[:,7].min()),
                geometry=check['geometry'],strict_flat=check['landing'],level=check['level'])


def summary(rows):
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), same_foot_landing=sum(r['simultaneous_ticks']>0 for r in rows),
           full_landing_load=sum(r['simultaneous_load_ticks']>0 for r in rows),
           plateau=sum(r['capped_ticks']>0 for r in rows),
           outside=sum(r['outside_rows']>0 for r in rows),
           min_normal_bw=min(r['min_normal_bw'] for r in rows),
           vertical_ok=sum(r['min_vertical_bw']>=.35 for r in rows),
           x_range=[min(r['minimum_x'] for r in rows),max(r['maximum_x'] for r in rows)],
           median_peak_bw=float(np.median([r['max_vertical_bw'] for r in rows])),
           median_lowest_mm=float(np.median([r['lowest_point_mm'] for r in rows])),
           unconfirmed=Counter(r['level']+1 for r in rows if not r['geometry']),
           both_confirmed=sum(r['geometry'] and r['strict_flat'] for r in rows),
           last_foot=Counter(r['foot'] for r in rows))


def run(d):
    pending = {r['id']:r for r in map(json.loads,open(d/'details.jsonl')) if r['safe'] and r['di']=='DOWN'}
    audit = json.loads((d/'support_geometry.json').read_text())['episodes']
    rows = []
    with tarfile.open(d/'traces.tar','r|*') as f:
        for m in f:
            key=Path(m.name).stem
            if m.name.endswith('.npz') and key in pending:
                with np.load(io.BytesIO(f.extractfile(m).read()),allow_pickle=False) as z:
                    rows.append(evaluate(z,pending.pop(key),audit[key]))
    require(not pending, 'missing safe downward runs')
    result = summary(rows)
    (d/'last_tread.json').write_text(json.dumps(dict(aggregate=result,episodes=rows),allow_nan=False))
    print(d.name, result, flush=True)


if __name__=='__main__':
    for path in sys.argv[1:]:
        run(Path(path))
