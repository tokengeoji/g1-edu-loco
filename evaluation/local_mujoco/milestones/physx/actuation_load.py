"""Replay physical joint commands and estimate mechanical load. No battery or linked motor model."""
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np


def one(z,hw):
    meta = json.loads(str(z['record']))
    q,vel,tau = np.split(z['state'],3,1)
    hz = meta['hz']
    assert hz in (200,500)
    factor = hz//50
    lo,hi,speed,cap = z['bounds'][2:]
    names = z['joint_names'].tolist()
    order = np.argsort(hw['actor_indices'])
    assert names==np.array(hw['order_physx'])[order].tolist()
    kp,kd = [np.array(hw[k])[order] for k in ('kp_nm_per_rad','kd_nm_per_rad_s')]
    target = np.clip(z['control'][:,7:36],lo,hi)
    if 'rate_targets' in z:
        target=z['rate_targets'][1:]
    if 'issued_targets' in z:
        target=z['issued_targets']
    lag = np.array(meta.get('control_delay_ticks',[0]*len(target)))
    ticks = np.arange(1,len(q))
    step = ticks//factor
    selected = step-(ticks%factor<lag[step])
    # Both position and velocity must be those available before the corresponding torque.
    keep = (selected>=0)&(z['control'][step,1]>0)
    t = ticks[keep]
    if not len(t):
        return names,None
    pos_error = target[selected[keep]]-q[t-1]
    proposed = pos_error*kp-vel[t-1]*kd
    np.testing.assert_allclose(tau[t],np.clip(proposed,-cap,cap),atol=2.e-5,rtol=0)
    work = (q[t]-q[t-1])*tau[t]
    return names,dict(ticks=np.full(29,len(t)),clipped=(abs(proposed)>cap).sum(0),
         over_speed=(abs(vel[t])>speed).sum(0),tracking2=(pos_error**2).sum(0),
         peak_error=np.max(abs(pos_error),axis=0),peak_raw_torque_ratio=np.max(abs(proposed)/cap,axis=0),
         peak_velocity_ratio=np.max(abs(vel[t])/speed,axis=0),
         positive_j=np.maximum(work,0).sum(0),absorbed_j=np.maximum(-work,0).sum(0))


def combine(rows):
    if not rows:
        return None
    z = {k:(np.max if k.startswith('peak_') else np.sum)([r[k] for r in rows],axis=0) for k in rows[0]}
    z['tracking_rms_rad'] = (z.pop('tracking2')/z['ticks'])**.5
    z['clipped_pct'] = 100*z['clipped']/z['ticks']
    z['active_count'] = np.sum([r['clipped']>0 for r in rows],axis=0)
    return dict(episodes_with_commands=len(rows),positive_j_mean=float(z['positive_j'].sum()/len(rows)),
                absorbed_j_mean=float(z['absorbed_j'].sum()/len(rows)),by_axis=z)


def audit(path):
    hw = json.loads((path/'after1/hardware.json').read_text())
    hashes = {v['id']:v['sha256']for v in map(json.loads,(path/'trials.jsonl').read_text().splitlines())}
    checked = json.loads((path/'support_geometry.json').read_text())['episodes']
    data = defaultdict(list)
    with tarfile.open(path/'traces.tar','r|*') as archive:
        for f in archive:
            if not f.name.endswith('.npz'):
                continue
            b = archive.extractfile(f).read()
            key = Path(f.name).stem
            assert hashlib.sha256(b).hexdigest()==hashes.pop(key)
            with np.load(io.BytesIO(b)) as z:
                meta = json.loads(str(z['record']))
                names,results = one(z,hw)
            if results is None:
                continue
            di = meta['di']
            data[di].append(results)
            a = checked.get(key)
            if a and a['geometry'] and a['landing'] and not a['contact']:
                data[di+'_confirmed'].append(results)
    assert not hashes
    out = {}
    for field,rows in data.items():
        v = combine(rows)
        axes = v.pop('by_axis')
        v['joints'] = {name:{k:x[i].item() for k,x in axes.items()} for i,name in enumerate(names)}
        out[field] = v
    return out


if __name__=='__main__':
    result = audit(Path(sys.argv[1]))
    for group,r in result.items():
        axes = r['joints']
        leg = sorted(axes,key=lambda k:-axes[k]['clipped_pct'])[:3]
        print(group,r['episodes_with_commands'],[round(r[k],2) for k in ('positive_j_mean','absorbed_j_mean')],
              [(k,round(axes[k]['clipped_pct'],4)) for k in leg if axes[k]['clipped']])
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
