"""Replay the repository's 20 ms position command limit without changing the recorded state."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np


def check(positions,speeds,mask):
    pos=np.asarray(positions,dtype=np.float64)
    assert pos.ndim==2 and pos.shape[1]==len(speeds)
    limit=np.asarray(speeds)/50.
    assert (limit>0.).all()
    use=np.asarray(mask,dtype=bool).copy()
    use[0]=False
    delta=abs(np.diff(pos,axis=0,prepend=pos[:1]))/limit
    applied=pos.copy()
    # The exact target before decision zero may be unavailable. By convention,
    # initialize at the first logged position-limited target and score from decision 1.
    for i in range(1,len(applied)):
        applied[i]=np.clip(pos[i],applied[i-1]-limit,applied[i-1]+limit)
    assert np.all(abs(np.diff(applied,axis=0))<=limit+1.e-10)
    gap=abs(pos-applied)
    return delta[use],gap[use]


def summary(rows,names):
    if not rows:
        return dict(episodes=0,commands=0)
    delta,change=(np.concatenate(x) for x in zip(*rows,strict=True))
    def counts(x):
        return dict(commands=int(x.any(axis=1).sum()),axes=int(x.sum()))
    altered=change>1.e-8
    return dict(episodes=len(rows),commands=len(delta),
          above_slope=counts(delta>1.),replay_changed=counts(altered),
          episodes_changed=sum(bool((v>1.e-8).any())for d,v in rows),
          max_delta_factor=float(delta.max(initial=0)),peak_gap_rad=float(change.max(initial=0)),
          gap_rms_rad=float(np.sqrt(np.mean(change*change))) if change.size else None,
          joints={name:dict(above=int((delta[:,i]>1.).sum()),changed=int(altered[:,i].sum()),
                    peak_gap_rad=float(change[:,i].max(initial=0)),
                    peak_delta_factor=float(delta[:,i].max(initial=0)))for i,name in enumerate(names)})


def audit(d):
    trial={r['id']:r['sha256']for r in map(json.loads,(d/'trials.jsonl').read_text().splitlines())}
    accepted=json.loads((d/'support_geometry.json').read_text())['episodes']
    hw=json.loads((d/'after1/hardware.json').read_text())
    names=[hw['order_physx'][i] for i in np.argsort(hw['actor_indices'])]
    rows={k:[] for k in ['UP','DOWN','UP_confirmed','DOWN_confirmed']}
    with tarfile.open(d/'traces.tar','r|*')as f:
        for m in f:
            if not m.name.endswith('.npz'):
                continue
            buf=f.extractfile(m).read()
            key=Path(m.name).stem
            assert hashlib.sha256(buf).hexdigest()==trial.pop(key)
            with np.load(io.BytesIO(buf))as z:
                rec=json.loads(str(z['record']))
                lo,hi,speed=z['bounds'][2:5]
                stream=z['control']
                assert rec['hz']==200 and z['joint_names'].tolist()==names
                result=check(np.clip(stream[:,7:36],lo,hi),speed,stream[:,1]>0)
            rows[rec['di']].append(result)
            g=accepted.get(key)
            if g and g['geometry'] and g['landing'] and not g['contact']:
                rows[rec['di']+'_confirmed'].append(result)
    assert not trial and len(rows['UP'])==len(rows['DOWN'])==100
    return {k:summary(v,names)for k,v in rows.items()}


if __name__=='__main__':
    d=Path(sys.argv[1])
    result=audit(d)
    for k,r in result.items():
        print(k,{a:b for a,b in r.items()if a!='joints'})
    Path('reports',d.name+'_slew.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
