"""Replay archived inputs through the released Actor and two trained heads."""
from pathlib import Path
import json
import sys
import numpy as np
from actor_drift import PUBLIC, sha, responses, read_panel, rms
from target_exposure import load_policy


def compare(previous, current):
    if current-previous != 50 or previous<750:
        raise ValueError('expected consecutive later checkpoints')
    released=Path('physx/lib/stair-model/exported/actor.onnx')
    assert sha(released.read_bytes())==PUBLIC
    a,b=load_policy(previous),load_policy(current)
    assert a[2]==b[2]
    hw=a[2]
    idx=np.array(hw['actor_indices'])
    assert sorted(idx.tolist())==list(range(29))
    axes=hw['order_physx']
    leg=np.array([any(t in name for t in ('hip_', 'knee_', 'ankle_')) for name in axes])
    wrist=np.array(['wrist_pitch' in name for name in axes])
    masks=dict(legs=leg,wrist_pitch=wrist,other=~(leg|wrist))
    assert leg.sum()==12 and wrist.sum()==2
    q,scale,sign,lo,hi=(np.array(hw[t]) for t in
        ('q_default_rad','action_scale_rad','actor_to_physx_sign','position_lower_rad','position_upper_rad'))
    assert (abs(sign)==1).all() and (scale>0).all() and (lo<hi).all()
    def target(x):
        return np.clip(q+scale*sign*x[:,idx],lo,hi)
    out=dict(public=PUBLIC,axes=hw['order_physx'],models={previous:a[3],current:b[3]},panels={})
    for ref in (1000,1050):
        x,old,mid,label=read_panel(ref)
        base=responses(x,released)
        y=responses(x,a[0])
        z=responses(x,b[0])
        for update,pred in [(previous,y),(current,z)]:
            if update in (1000,1050):
                np.testing.assert_array_equal(pred,old if update==1000 else mid)
        # The same clamp is applied to each mean. This does not replay rate limiting, delay or PD.
        rad0,rad1=target(y),target(z)
        p=dict(archive=sha(Path(f'audit/shadow_{ref}/observations.tar').read_bytes()),groups={})
        for k in ('DOWN_walk','UP_walk','all'):
            m=label==k if k!='all' else np.ones(len(x),bool)
            d0,d1,move=(v[m][:,idx].astype('float64') for v in (y-base,z-base,z-y))
            by=np.mean(move**2,axis=0)
            np.testing.assert_allclose(by.mean(),rms(move)**2,rtol=1e-12,atol=1e-15)
            p['groups'][k]=dict(n=int(m.sum()),before=rms(d0),after=rms(d1),change_rms=rms(move),
                                change_rms_by_axis=np.sqrt(by).tolist(),fraction_by_axis=(by/by.sum()).tolist())
            g=p['groups'][k]
            g['body']={}
            dm=rad1[m]-rad0[m]
            for name,use in masks.items():
                g['body'][name]=dict(axes=int(use.sum()),before=rms(d0[:,use]),after=rms(d1[:,use]),
                    mse_contribution=(rms(d1[:,use])**2-rms(d0[:,use])**2)*float(use.mean()),
                    target_change_rms_rad=rms(dm[:,use]),target_fraction=float((dm[:,use]**2).sum()/(dm**2).sum()))
            np.testing.assert_allclose(sum(v['mse_contribution'] for v in g['body'].values()),
                                       g['after']**2-g['before']**2,rtol=1e-10,atol=1e-14)
        out['panels'][ref]=p
    return out


if __name__=='__main__':
    print(json.dumps(compare(*map(int,sys.argv[1:])),indent=2,allow_nan=False))
