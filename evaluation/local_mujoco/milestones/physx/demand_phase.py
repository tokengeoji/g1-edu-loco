"""Time motor saturation and speed overrun against the applied command and sequential supports."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import hashlib
import io
import json
import sys
import tarfile

import numpy as np


def phase(z, hw, detail):
    meta=json.loads(str(z['record']))
    assert meta['hz']==200 and 'control_delay_ticks' not in meta and meta['id']==detail['id']
    q,v,tau = np.split(z['state'],3,1)
    names = z['joint_names'].tolist()
    keys = [hw['order_physx'].index(n) for n in names]
    kp,kd=[np.array(hw[k])[keys] for k in ('kp_nm_per_rad','kd_nm_per_rad_s')]
    lo,hi,velocity,cap = z['bounds'][2:]
    target=np.clip(z['control'][:,7:36],lo,hi)
    if 'rate_targets' in z:
        target=z['rate_targets'][1:]
    if 'issued_targets' in z:
        target=z['issued_targets']
    # Index t receives the torque for step t+1 (one-based sequential support timestamps).
    t=np.arange(1,len(q))
    t=t[z['control'][t//4,1]>0]
    demand=kp*(target[t//4]-q[t-1])-kd*v[t-1]
    np.testing.assert_allclose(tau[t],np.clip(demand,-cap,cap),atol=2.e-5,rtol=0.)
    out={}
    for kind,data in [('demand',demand/cap),('speed',v[t]/velocity)]:
        for j in np.flatnonzero((abs(data)>1.).any(axis=0)):
            affected=np.flatnonzero(abs(data[:,j])>1.)
            first=affected[0]
            actual=t[first]
            last_in_pulse=affected[np.flatnonzero(np.r_[np.diff(affected)>1,True])[0]]
            peak=affected[np.argmax(abs(data[affected,j]))]
            level=int(np.searchsorted(detail['ticks'],actual,side='right'))
            prior=actual-actual%4
            ctrl=prior//4
            at_issue=kp[j]*(target[ctrl,j]-q[prior-1,j])-kd[j]*v[prior-1,j]
            if kind=='demand' and prior==actual:
                assert abs(at_issue)>cap[j]
            out[kind,names[j]]=dict(level=level,first_ms=int(actual*5),phase=int(actual%4),
              positive=bool(data[first,j]>0),detected_on_issue=bool(abs(at_issue)>cap[j]),
              duration_ms=int(5*(last_in_pulse-first+1)),peak=float(abs(data[peak,j])),
              excess_target_mrad=float(1000*(abs(data[peak,j])-1)*cap[j]/kp[j]) if kind=='demand' else None)
    return out


def summarize(rows):
    axes=defaultdict(list)
    for row in rows:
        for key,x in row.items():
            axes[key].append(x)
    out=dict(episodes=len(rows),no_saturation=sum(all(k[0]!='demand' for k in r) for r in rows),
             no_overrun=sum(not bool(r) for r in rows),axes={})
    for (kind,axis),group in sorted(axes.items()):
        def values(k):
            return [x[k] for x in group]
        out['axes'][kind+'_'+axis]=dict(episodes=len(group),positive=sum(values('positive')),
             prior_support=dict(Counter(values('level'))),substep=dict(Counter(values('phase'))),
             at_issue=sum(values('detected_on_issue')),first_ms=median(values('first_ms')),
             pulse_ms=median(values('duration_ms')),peak_median=median(values('peak')),peak_max=max(values('peak')),
             excess_target_mrad=median(values('excess_target_mrad')) if kind=='demand' else None)
    return out


def analyze(d):
    hw=json.loads((d/'after1/hardware.json').read_text())
    verified=json.loads((d/'support_geometry.json').read_text())['episodes']
    details={x['id']:x for x in map(json.loads,(d/'details.jsonl').read_text().splitlines())}
    remaining={x['id']:x['sha256'] for x in map(json.loads,(d/'trials.jsonl').read_text().splitlines())}
    assert len(details)==len(remaining)==200
    groups={s:[] for s in ['UP','DOWN','UP_confirmed','DOWN_confirmed']}
    with tarfile.open(d/'traces.tar','r|*') as arc:
        for f in arc:
            if not f.name.endswith('.npz'):
                continue
            k=Path(f.name).stem
            b=arc.extractfile(f).read()
            assert remaining.pop(k)==hashlib.sha256(b).hexdigest()
            row=details[k]
            with np.load(io.BytesIO(b)) as z:
                r=phase(z,hw,row)
            groups[row['di']].append(r)
            v=verified.get(k)
            assert bool(v)==row['safe']
            if v and v['geometry'] and v['landing'] and not v['contact']:
                groups[row['di']+'_confirmed'].append(r)
    assert not remaining
    return {s:summarize(v) for s,v in groups.items()}


if __name__=='__main__':
    d=Path(sys.argv[1])
    result=analyze(d)
    dest=Path('reports')/(d.name+'_phase.json')
    for key,group in result.items():
        print(key,group['episodes'],group['no_saturation'],group['no_overrun'])
        for j,values in group['axes'].items():
            if values['episodes']>=5:
                print(j,values)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
