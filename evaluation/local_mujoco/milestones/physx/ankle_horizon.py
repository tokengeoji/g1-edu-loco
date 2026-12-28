"""Predict up to four 5 ms ankle positions using only joint observations and target history."""
import hashlib
import json
from pathlib import Path

import numpy as np

LEADS=np.arange(1,5,dtype=float)*.005
MARGIN=.020


def read(p):
    return json.loads(p.read_bytes())


def compress_pair(out,tag,i,sample,h,batch,ticks):
    ix=np.argsort(h['actor_indices'])[-4:]
    assert [h['order_physx'][j] for j in ix]==[s+'_ankle_'+k+'_joint' for k in ('pitch','roll') for s in ('left','right')]
    assert np.all(np.array(h['actor_to_physx_sign'])[ix]==1.)
    x=batch['critic_input']
    assert x.shape==(5880,792) and batch['valid'].all()
    obs=np.stack([x[:,300:304],x[:,532:536],x[:,764:768],batch['raw_action'][:,25:29]],2)
    state=ticks['q'][...,ix]
    speed=ticks['dq'][...,ix]
    torque=ticks['torque'][...,ix]
    stance=ticks['active']
    out.mkdir(exist_ok=True)
    path=out/f'{tag}{i}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,obs=obs,command=x[:,69],age=batch['episode_tick'],slot=batch['slot'],
                          reason=batch['reason'],angles=state,active=stance,speed=speed,torque=torque,
                          lag=ticks['delay'][::4,:,0],applied=ticks['applied'][...,ix],
                          batch=sample['windows'][i]['batch'],ticks=sample['windows'][i]['ticks'])
    return path


def extract(out,folder,h):
    """Read each archived pair once, keeping only inputs and labels for this study."""
    from contextlib import ExitStack
    for tag in ('fx','fy'):
        for i in (0,1):
            prefix=f'gpu1_ppo_346_{tag}_'
            sample=read(folder/(prefix+'sample.json'))
            with ExitStack() as stack:
                streams=[]
                for kind in ('batch','ticks'):
                    p=folder/f'{prefix}{kind}{i}.npz'
                    assert hashlib.sha256(p.read_bytes()).hexdigest()==sample['windows'][i][kind]
                    streams.append(stack.enter_context(np.load(p,allow_pickle=False)))
                compress_pair(out,tag,i,sample,h,*streams)


def signals(obs,hw):
    """Network features. No terrain, phase, timing of future packets or simulation states."""
    ix=np.argsort(hw['actor_indices'])[-4:]
    assert [hw['order_physx'][j]for j in ix]==[s+'_ankle_'+k+'_joint' for k in ('pitch','roll')
                                              for s in ('left','right')]
    def a(key):
        return np.asarray(hw[key],float)[ix]
    assert np.all(a('actor_to_physx_sign')==1.)
    offset,scale,low,high=map(a,['q_default_rad','action_scale_rad','position_lower_rad','position_upper_rad'])
    q=obs[...,0]+offset
    dq=obs[...,1]/.05
    prev=np.clip(offset+scale*obs[...,2],low,high)
    target=np.clip(offset+scale*obs[...,3],low,high)
    x=np.stack([.02*dq,prev-q,target-q],axis=-1)
    return x,q,low,high


def load_segment(p,hw,folder):
    seed,i=p.stem[:2],int(p.stem[-1])
    meta=read(folder/f'gpu1_ppo_346_{seed}_sample.json')
    assert meta['seed']==(31003 if seed=='fx' else 31004) and meta['test']['feedback']=='gpu1_physxfit_200'
    assert meta['directions']==['up','down']*7 and meta['windows'][i]['index']==i
    with np.load(p,allow_pickle=False) as z:
        for key in ('batch','ticks'):
            assert meta['windows'][i][key]==str(z[key])
        age,cmd,reason=[z[key].reshape(420,14) for key in ('age','command','reason')]
        mask=(cmd>0)&(age>0)
        mask[0]=False
        a,j=np.where(mask)
        s=a*4
        assert np.array_equal(z['slot'].reshape(420,14)[a,j],j)
        obs=z['obs'].reshape(420,14,4,4).astype(float)
        # The raw action sample is available only as a proposal, never as a label.
        np.testing.assert_array_equal(obs[a,j,:,2],obs[a-1,j,:,3])
        x,q,lo,hi=signals(obs[a,j],hw)
        t=s[:,None]+np.arange(4)
        active=z['active'][t,j[:,None]]
        assert active[:,0].all() and np.all(np.diff(active.astype(int),axis=1)<=0)
        raw=z['angles']
        before=raw[s-1,j].astype(float)
        truth=raw[t,j[:,None]].astype(float).transpose(0,2,1)
        err_q=float(np.max(abs(before-q)))
        err_vel=float(np.max(abs(x[...,0]/.02-z['speed'][s-1,j])))
        assert err_q<=.010001 and err_vel<=.50001
        # All labels follow the observed tick. No sample extends over a reset.
        assert np.all(active[reason[a,j]==0])
        delay=z['lag'][a,j].astype(int)
        will_issue=(np.arange(4)[None,:]>=delay[:,None])
        expected=q[:,None,:]+np.where(will_issue[:,:,None],x[:,None,:,2],x[:,None,:,1])
        applied=z['applied'][t,j[:,None]]
        np.testing.assert_allclose(expected[active],applied[active],atol=4e-7,rtol=0.)
        return dict(x=x,q=q,truth=truth,before=before,active=active,slot=j,age=age[a,j],
                    at=a,lag=delay,lo=lo,hi=hi,err_q=err_q,err_dq=err_vel)


def fit(parts,axes):
    weights=[]
    for t in range(4):
        xx,yy=[],[]
        for z in parts:
            mask=z['active'][:,t]
            xx.append(z['x'][mask,axes].reshape(-1,3))
            yy.append((z['truth'][mask,axes,t]-z['q'][mask,axes]).ravel())
        beta,_,rank,_=np.linalg.lstsq(np.concatenate(xx),np.concatenate(yy),rcond=None)
        assert rank==3
        weights.append(beta)
    return np.stack(weights)


def predict(x,q,beta):
    shape=q.shape+(4,)
    return dict(current=np.broadcast_to(q[...,None],shape),
                linear=q[...,None]+x[...,0,None]*(LEADS/.02),
                learned=q[...,None]+x@beta.T)


def assess(z,axes,beta,moving=None,include_ongoing=False):
    x=z['x'][:,axes]
    q=z['q'][:,axes]
    truth=z['truth'][:,axes]
    lo,hi=z['lo'][axes],z['hi'][axes]
    before=z['before'][:,axes]
    keep=(before>=lo)&(before<=hi)
    if include_ongoing:
        keep[:]=True
    if moving is not None:
        keep&=moving[:,None]
    use=np.broadcast_to(z['active'][:,None,:],truth.shape)&keep[...,None]
    crossing=((truth<lo[:,None])|(truth>hi[:,None]))&use
    event=crossing.any(2)
    output={}
    for mode,y in predict(x,q,beta).items():
        error=y-truth
        row=dict(samples=int(use.sum()),decisions=int(keep.sum()),crossed=int(event.sum()),
                 abs_error=float(abs(error[use]).sum()),squared_error=float((error[use]**2).sum()))
        for name,pad in [('exact',0.),('warning',MARGIN)]:
            # An alarm must predict the correct joint and the correct end of the range.
            low=(y<lo[:,None]+pad).any(2)&keep
            high=(y>hi[:,None]-pad).any(2)&keep
            l=((truth<lo[:,None])&use).any(2)
            h=((truth>hi[:,None])&use).any(2)
            hits=int(((low&l)|(high&h)).sum())
            row[name]=dict(hits=hits,miss=int(event.sum()-hits),
                           extra=int(((low&~l)|(high&~h)).sum()))
        output[mode]=row
    return output

def add(parts):
    if isinstance(parts[0],dict):
        return {k:add([p[k]for p in parts])for k in parts[0]}
    return sum(parts)


def process(directory,h,folder):
    segments=[load_segment(directory/(t+'.npz'),h,folder)for t in ('fx0','fx1','fy0','fy1')]
    result=dict(sources={},simultaneous_max_q_error=max(s['err_q'] for s in segments),
                simultaneous_max_velocity_error=max(s['err_dq'] for s in segments),
                horizon_ms=[5,10,15,20],pad_rad=MARGIN)
    for tag in ('fx','fy'):
        prefix=f'gpu1_ppo_346_{tag}_'
        for i,m in enumerate(read(folder/(prefix+'sample.json'))['windows']):
            for word in ('batch','ticks'):
                result['sources'][prefix+word+str(i)+'.npz']=m[word]
    for tag,axes in [('pitch',slice(0,2)),('roll',slice(2,4))]:
        beta=fit(segments[:2],axes)
        info=result[tag]=dict(weights=beta.tolist())
        for k,group in [('fit',segments[:2]),('held',segments[2:])]:
            info[k]=add([assess(z,axes,beta)for z in group])
            info[k+'_including_ongoing']=add([assess(z,axes,beta,include_ongoing=True)for z in group])
        for s,i in [('up',0),('down',1)]:
            info['held_'+s]=add([assess(z,axes,beta,z['slot']%2==i) for z in segments[2:]])
        for lag in range(5):
            info['held_'+str(lag)]=add([assess(z,axes,beta,z['lag']==lag)for z in segments[2:]])
        print(tag,np.round(beta[-1],5))
        for k,r in info['held'].items():
            print(k,r['decisions'],r['crossed'],round(r['abs_error']/r['samples'],5),
                  list(r['exact'].values()),list(r['warning'].values()))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,default=Path('upload'))
    parser.add_argument('--hardware',type=Path,default=Path('pilots/gpu1_physxfit_200/after1/hardware.json'))
    parser.add_argument('--extract',action='store_true')
    args=parser.parse_args()
    hw=read(args.hardware)
    if args.extract:
        extract(args.directory,args.source,hw)
    out=process(args.directory,hw,args.source)
    out['hardware_sha256']=hashlib.sha256(args.hardware.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
