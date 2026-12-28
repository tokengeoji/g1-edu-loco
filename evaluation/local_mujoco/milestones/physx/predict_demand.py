"""One gain shared by all 29 actuators. Use only the last command and current observations."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ppo_delay import cycle


def features(body,action,h):
    arr=np.array
    order=arr(h['actor_indices'])
    sign=arr(h['actor_to_physx_sign'])
    nom=arr(h['q_default_rad'])
    sc=arr(h['action_scale_rad'])
    lo=arr(h['position_lower_rad'])
    hi=arr(h['position_upper_rad'])
    kp=arr(h['kp_nm_per_rad'])
    kd=arr(h['kd_nm_per_rad_s'])
    cap=arr(h['max_motor_torque_nm'])
    def target(raw):
        return np.clip(nom+sc*raw[...,order]*sign,lo,hi)
    q=nom+sign*body[...,275:304][...,order]
    v=sign*body[...,507:536][...,order]/.05
    now=kp*(target(action)-q)-kd*v
    prior=kp*(target(body[...,739:768])-q)-kd*v
    correction=-kp*v*.010
    return now,correction,-np.clip(prior,-cap,cap),kp*.01+kd*.5,cap


def fit(base,regressor,true,cap):
    y=(true-base)/cap
    x=regressor/cap
    return float((x*y).sum()/np.square(x).sum())


def score(predictions,truth,uncertainty,cap):
    events=abs(truth)>cap
    def residual(v):
        err=abs(v-truth)
        potential=abs(v)+uncertainty>cap
        return dict(axes=int(err.size),abs_sum_nm=float(err.sum()),square_sum=float((err**2).sum()),
                    hits=int((potential&events).sum()),wrong=int((potential&~events).sum()),
                    missed=int((~potential&events).sum()))
    return {k:residual(v)for k,v in predictions.items()}


def trial(b,t,h,coef):
    nt,n=t['active'].shape
    assert (nt,n)==(1680,14)
    def data(k):
        return b[k].reshape(nt//4,n,*b[k].shape[1:])
    obs=data('critic_input')[...,:768]
    raw=data('raw_action')
    base,velocity,prior,uncertainty,cap=features(obs,raw,h)
    lag=t['delay'][::4,:,0].astype(int)
    ok,span=cycle(data('episode_tick'),data('reason'),t['active'],lag,obs[:,:,69])
    eligible=ok&(span>0)
    r,j=np.where(eligible)
    tick=4*r+lag[eligible]
    truth=t['requested'][tick,j].astype(float)
    for values in [obs,raw,truth]:
        assert np.isfinite(values).all()
    assert np.array_equal(obs[r+1,j,-29:],raw[r,j])
    offset=base[eligible]+velocity[eligible]
    if coef is None:
        coef=fit(offset,prior[eligible],truth,cap)
    pred=dict(current=base[eligible],velocity=offset,previous=offset+coef*prior[eligible])
    groups={'all':np.ones(len(j),bool),'up':j%2==0,'down':j%2==1}
    groups.update({'delay_'+str(k):lag[eligible]==k for k in range(5)})
    result={}
    for key,mask in groups.items():
        result[key]=score({k:v[mask]for k,v in pred.items()},truth[mask],uncertainty,cap)
    return dict(coefficient=coef,eligible=len(j),groups=result)


def combine(rows):
    assert len(rows)==4
    data=dict(training=rows[0],continuation=rows[1],held=rows[2:])
    assert len(set(r['coefficient'] for r in rows))==1
    joined={}
    for group in rows[0]['groups']:
        res=joined[group]={}
        for k in rows[0]['groups'][group]:
            a,b=[r['groups'][group][k] for r in rows[2:]]
            m={i:a[i]+b[i]for i in a}
            res[k]=dict(**m,mae=m['abs_sum_nm']/m['axes'],rmse=(m['square_sum']/m['axes'])**.5)
    data['independent_seed']=joined
    return data


if __name__=='__main__':
    path=Path(sys.argv[1])
    h=json.loads(Path('pilots/gpu1_physxfit_200/after1/hardware.json').read_text())
    parts=[]
    coef=None
    for tag in ('fx','fy'):
        prefix='gpu1_ppo_346_'+tag+'_'
        meta=json.loads((path/(prefix+'sample.json')).read_text())
        assert meta['seed']==(31003 if tag=='fx' else 31004)
        for i in range(2):
            files=[path/(prefix+k+str(i)+'.npz') for k in ('batch','ticks')]
            assert all(hashlib.sha256(f.read_bytes()).hexdigest()==meta['windows'][i][k]
                       for f,k in zip(files,('batch','ticks')))
            with np.load(files[0])as b,np.load(files[1])as t:
                row=trial(b,t,h,coef)
            coef=row['coefficient']
            parts.append(row)
    Path(sys.argv[2]).write_text(json.dumps(combine(parts),indent=2,allow_nan=False)+'\n')
