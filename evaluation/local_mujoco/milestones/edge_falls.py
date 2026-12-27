"""Bound the possible safety benefit of changing a floor-reference termination."""
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
from verify_ticks import require


def audit(d):
    all_rows = [x for x in map(json.loads,open(d/'details.jsonl')) if x['di']=='UP']
    require(len(all_rows)==100,'ascent count')
    pending={x['id'] for x in all_rows if x['edge_fall']}
    n=len(pending)
    out=dict(changed=n,unsafe_before=0,joint_before=0,contact_before=0)
    if not n:
        return out
    with tarfile.open(d/'traces.tar') as f:
        for m in f:
            key=Path(m.name).stem
            if not m.name.endswith('.npz') or key not in pending:
                continue
            pending.remove(key)
            with np.load(io.BytesIO(f.extractfile(m).read()),allow_pickle=False) as z:
                # Exclude the last tick as well. Charge no counterfactual violation.
                q,dq,tau=np.split(z['state'][:-1],3,axis=1)
                lo,hi,elo,ehi,speed,effort=z['bounds']
                joint=bool(np.any((q<np.maximum(lo,elo))|(q>np.minimum(hi,ehi))|
                              (abs(dq)>speed)|(abs(tau)>effort)))
                c=z['contacts']
                b=z['body_names'].tolist()
                foot=[b.index(side+'_ankle_roll_link') for side in ('left','right')]
                touch=bool(np.any((c[:,0]<=len(q)) & (c[:,3]>0) & ~np.isin(c[:,1],foot)))
                out['joint_before']+=joint
                out['contact_before']+=touch
                out['unsafe_before']+=joint or touch
    require(not pending,'missing edge-fall trace')
    out['possible_remaining']=n-out['unsafe_before']
    return out


if __name__=='__main__':
    totals={}
    for d in map(Path,sys.argv[2:]):
        if (d/'ready').is_file():
            totals[d.name]=audit(d)
    Path(sys.argv[1]).write_text(json.dumps(totals,indent=2,allow_nan=False)+'\n')
    print({k:sum(v.get(k,0) for v in totals.values()) for k in
        ('changed','joint_before','contact_before','unsafe_before','possible_remaining')})
