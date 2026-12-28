"""At what point in a 20 ms decision do the raw and the issued targets exhaust the motor bound?"""
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def series(z,hardware,folder):
    meta=json.loads(str(z['record']))
    q,dq,tau=np.split(z['state'],3,axis=1)
    assert meta['hz']==200 and 'control_delay_ticks' not in meta
    keys=[hardware['order_physx'].index(s)for s in z['joint_names'].tolist()]
    kp,kd=[np.asarray(hardware[k])[keys]for k in ('kp_nm_per_rad','kd_nm_per_rad_s')]
    lo,hi,velocity,cap=z['bounds'][2:]
    raw=np.clip(z['control'][:,7:36],lo,hi)
    has='issued_targets' in z
    assert has==folder.name.endswith('_reserve')
    issued=z['issued_targets'] if has else raw
    t=np.arange(1,len(q))
    t=t[z['control'][t//4,1]>0]
    k=t//4
    before=kp*(raw[k]-q[t-1])-kd*dq[t-1]
    after=kp*(issued[k]-q[t-1])-kd*dq[t-1]
    # The pre-filter torque holds the actual states fixed; it is not an alternate trajectory.
    np.testing.assert_allclose(tau[t],np.clip(after,-cap,cap),atol=2.e-5,rtol=0)
    move=z['control'][:,1]>0
    modified=abs(issued[move]-raw[move])
    sat=abs(after)>cap
    return dict(di=meta['di'],ticks=len(t),decisions=int(move.sum()),no_overlap=meta.get('infeasible_axes',0),
                changed=int((modified>1.e-9).any(1).sum()),modified_axes=int((modified>1.e-9).sum()),
                max_change=float(modified.max(initial=0.)),saturated_episodes=int(sat.any()),
                saturated_joints=sat.sum(0),pre_joints=(abs(before)>cap).sum(0),
                max_force_ratio=float((abs(after)/cap).max(initial=0.)),
                max_pre_ratio=float((abs(before)/cap).max(initial=0.)),
                phases=[int(sat[t%4==i].sum())for i in range(4)],
                pre_phases=[int((abs(before[t%4==i])>cap).sum())for i in range(4)],
                actual_limit=int((abs(tau[t])>cap).sum()),speed_limit=int((abs(dq[t])>velocity).sum()))

def aggregate(group,labels):
    data=dict(n=len(group))
    for k in group[0]:
        if k=='di':
            continue
        x=np.asarray([r[k]for r in group])
        if k.startswith('max_'):
            data[k]=float(x.max())
        elif k in ('pre_joints','saturated_joints'):
            data[k]=dict(zip(labels,x.sum(0).tolist()))
        else:
            data[k]=x.sum(0).tolist()
    assert sum(data['saturated_joints'].values())==sum(data['phases'])
    assert sum(data['pre_joints'].values())==sum(data['pre_phases'])
    return data


def scan(folder):
    hw=read(folder/'after1/hardware.json')
    ledger={x['id']:x['sha256']for x in map(json.loads,(folder/'trials.jsonl').read_text().splitlines())}
    assert len(ledger)==200
    rows=[]
    labels=None
    with tarfile.open(folder/'traces.tar','r|*')as t:
        for entry in t:
            if not entry.name.endswith('.npz'):
                continue
            stream=t.extractfile(entry).read()
            assert hashlib.sha256(stream).hexdigest()==ledger.pop(Path(entry.name).stem)
            with np.load(io.BytesIO(stream))as z:
                if labels is None:
                    labels=z['joint_names'].tolist()
                assert labels==z['joint_names'].tolist()
                rows.append(series(z,hw,folder))
    assert not ledger
    return {di:aggregate([r for r in rows if r['di']==di],labels)for di in ('UP','DOWN')}


if __name__=='__main__':
    parent=Path('pilots/gpu1_f200b_0_first3')
    candidate=Path('pilots/gpu1_f200b_0_reserve')
    out={}
    for folder in [parent,candidate]:
        data=out[folder.name]=scan(folder)
        for k,d in data.items():
            assert d['n']==100
            print(folder.name,k,d['changed'],d['decisions'],d['saturated_episodes'],
                  d['pre_phases'],d['phases'],d['no_overlap'],d['actual_limit'])
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
