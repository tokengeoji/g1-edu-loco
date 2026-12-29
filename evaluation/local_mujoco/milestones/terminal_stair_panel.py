"""Verify the terminal tick on fixed stair panels before offloading raw traces."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from verify_ticks import require


def reason(z, r):
    if r['outcome']=='exit':
        pose = z['pose'][-1]
        points = pose[:3],pose[4:7],pose[7:10]
        at = 'landing' if r['arrive'] is not None else 'route'
        violations = []
        for body,p in zip(('torso','L','R'),points):
            if abs(p[1])>=.65:
                violations.append(body+(' +y' if p[1]>0 else ' -y'))
            if p[0]<0 or p[0]>6.4:
                violations.append(body+' x')
        return at+' exit '+(', '.join(violations) or 'floor only')
    require(r['outcome']=='guard','terminal reason')
    q,dq,tau=np.split(z['state'],3,axis=1)
    lo,hi,_,_,speed,torque=z['bounds']
    delta=np.maximum(lo-q,q-hi)
    def held(mask,seconds):
        width=round(seconds*r['hz'])
        return (len(mask)>=width) & mask[-width:].all(0)
    angle=(delta[-1]>.05) | held(delta>0,.30)
    require(np.count_nonzero(angle)==1,'single angle trip')
    require(not held(np.abs(dq)>speed,.1).any() and not held(np.abs(tau)>torque,.1).any(),'simultaneous trip')
    j=int(np.argmax(angle))
    kind=' immediate' if delta[-1,j]>.05 else ' sustained'
    return 'guard '+str(z['joint_names'][j])+(' high' if q[-1,j]>hi[j] else ' low')+kind


def panel(path):
    require(json.loads((path/'verified.json').read_bytes())['verified'],'ticks')
    records = {r['id']:r for r in map(json.loads,(path/'trials.jsonl').read_text().splitlines())}
    details = {r['id']:r for r in map(json.loads,(path/'details.jsonl').read_text().splitlines())}
    require(len(records)==200 and records.keys()==details.keys(),'coverage')
    result={d:dict(termination=Counter(),guard_after_level=Counter(),exit_after_level=Counter()) for d in ('UP','DOWN')}
    with tarfile.open(path/'traces.tar','r|*') as stream:
        for item in stream:
            if not item.name.endswith('.npz'):
                continue
            key=Path(item.name).stem
            r=records.pop(key)
            mode=r['outcome']
            group=result[r['di']]
            if mode in ('guard','exit'):
                data=stream.extractfile(item).read()
                require(sha256(data).hexdigest()==r['sha256'],'trace')
                with np.load(io.BytesIO(data),allow_pickle=False) as z:
                    label=reason(z,r)
                group[mode+'_after_level'][details[key]['level']]+=1
            else:
                label=mode
            group['termination'][label]+=1
    require(not records and all(sum(g['termination'].values())==100 for g in result.values()),'missing records')
    return result


if __name__=='__main__':
    panels=['boundary/gpu0_u946','boundary/gpu1_u1550','pilots/gpu1_f200b_6700']
    print(json.dumps({Path(p).name:panel(Path(p)) for p in panels},indent=2,sort_keys=True))
