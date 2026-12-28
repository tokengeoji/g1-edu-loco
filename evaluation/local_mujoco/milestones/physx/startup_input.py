"""Isolate startup image dependence on fixed, noisy native policy observations."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch.distributions import Independent, Normal
sys.path.insert(0,str(Path(__file__).resolve().parent))
from feedback_drift import inputs, read, sha, ex, export_residual


def select_means(tag,i,archive,out,digest):
    """Retain observed frame means and IMU inputs, without storing the images."""
    age=archive['episode_tick']
    idx=archive['depth_index'][:,-1]
    obs=archive['critic_input']
    depths=archive['depth_frames'][idx].mean(axis=(-2,-1))
    assert age.shape==depths.shape==(5880,) and obs.shape==(5880,792)
    memory=archive['feedback_memory'][:,0]
    assert abs(depths[age==0]-memory[age==0]).max()<1.e-6
    out.mkdir(exist_ok=True)
    path=out/f'{tag}{i}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,age=age,depth=depths,imu=obs[:,45:48],memory=memory,slot=archive['slot'],
                            command=obs[:,69],source=digest)
    return path

def read_all(cache,names):
    parts=[]
    for i,(name,h) in enumerate(names.items()):
        with np.load(cache/f"f{'xy'[i//2]}{i%2}.npz")as z:
            assert str(z['source'])==h
            parts.append({k:z[k]for k in z.files if k!='source'})
    data={k:np.concatenate([p[k] for p in parts])for k in parts[0]}
    idx=np.arange(5880)
    sample=idx[(idx//14)%5==idx%14%5]
    retained=np.concatenate([sample+i*5880 for i in range(4)])
    assert np.array_equal(data['slot'],np.tile(np.arange(14),1680))
    return data,retained


def state_groups(age):
    assert age.shape==(23520,) and (age%4==0).all()
    time=np.arange(len(age))//14
    start=time-age//4
    assert np.all(start>=0) and np.all(start//840==time//840)
    return start*14+np.arange(len(age))%14


def consecutive(data,sampled,memory,moving):
    age=data['age']
    groups=state_groups(age)
    first=groups[sampled]
    np.testing.assert_array_equal(data['memory'][sampled],memory)
    np.testing.assert_array_equal(data['command'][sampled]>0,moving)
    assert np.all(age[first]==0)
    representatives=np.unique(first[moving])
    # The exposure at reset is delivered twice due to one policy interval latency.
    ref=data['depth'][representatives]
    np.testing.assert_allclose(data['depth'][representatives+14],ref,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(data['depth'][first],memory,rtol=0,atol=1.e-6)
    result={}
    guesses={}
    for label,indices in [('second',[2]),('fifth',[5]),('median3',[0,2,3]),('median5',[0,2,3,4,5]),
                          ('last20',list(range(30,50)))]:
        a=representatives[:,None]+14*np.asarray(indices)
        assert np.all(groups[a]==representatives[:,None]) and np.all(data['command'][a]==0)
        values=np.median(data['depth'][a],axis=1)
        shift=values-ref
        p=np.median(data['imu'][a],axis=1)
        before=data['imu'][representatives]
        change=np.linalg.norm(p-before,axis=1)
        if label=='median3':
            for name,bias in (('less',-.01),('more',.01)):
                changed=data['depth'][a].copy()
                changed[:,0]=np.clip(changed[:,0]+bias,0.,1.)
                temp=memory.copy()
                temp[moving]=np.median(changed,axis=1)[np.searchsorted(representatives,first[moving])]
                guesses['median3_'+name]=torch.from_numpy(temp)
        estimates=memory.copy()
        estimates[moving]=values[np.searchsorted(representatives,first[moving])]
        guesses[label]=torch.from_numpy(estimates)
        result[label]={}
        for j,d in enumerate(('up','down')):
            k=representatives%2==j
            result[label][d]=dict(episodes=int(k.sum()),shift=quantiles(shift[k]),
                                  abs_shift=quantiles(abs(shift[k])),gravity_difference_norm=quantiles(change[k]))
    return guesses,result


def group_start(slots,age):
    # One out of five decisions per lane retained. Reconstruct the exact episode origin.
    idx=np.arange(5880)
    selected=idx[(idx//14)%5==idx%14%5]
    n=len(selected)
    assert slots.shape==age.shape==(4*n,)
    np.testing.assert_array_equal(slots,np.tile(selected%14,4))
    assert (age%4==0).all()
    ts=np.tile(selected//14,4)+np.repeat([0,420,0,420],n)
    start=ts-age//4
    assert np.all(start>=0)
    seed=np.repeat([0,0,1,1],n)
    group=(seed*14+slots)*840+start
    return group


def startup(frames,memory,slots,age,moving):
    group=group_start(slots,age)
    rows=[]
    estimates=memory.copy()
    for g in np.unique(group):
        a=np.flatnonzero(group==g)
        sample=a[moving[a]]
        assert np.ptp(memory[a])<1.e-7
        if not len(sample):
            continue
        before=a[(age[a]>=120)&(age[a]<200)]
        assert len(before)==4
        assert np.all(age[before]<age[sample[0]]) and not moving[before].any()
        estimates[sample]=np.median(frames[before])
        rows.append((slots[a[0]]%2,memory[a[0]],estimates[sample[0]],len(sample)))
    return estimates,np.asarray(rows)


def quantiles(values):
    return np.quantile(values,[0,.25,.50,.75,1]).tolist()


@torch.no_grad()
def analyze(base,source,cache):
    torch.set_num_threads(1)
    names,x=inputs(source)
    pilot=Path('pilots/gpu1_physxfit_200')
    law,_,recipe,folder=export_residual.prepare(pilot)
    assert sha(base)==recipe['base']=='8cb6d411c41db75a2263ee070162842b734aed4044499f8f46648480d06cbc34'
    hw=read(pilot/'after1/hardware.json')
    index=np.argsort(hw['actor_indices'])
    labels=[hw['order_physx'][j]for j in index]
    sign=torch.tensor(hw['actor_to_physx_sign'])[index]
    nominal=torch.tensor(hw['q_default_rad'])[index]*sign
    saved=torch.load(base,weights_only=True,map_location='cpu')
    net=ex.StairMeanPolicy().eval()
    net.load_state_dict(saved['mean_policy'])
    body,depth,memory=x['body'],x['depth'],x['feedback_memory']
    assert torch.equal(memory[:,1],(x['episode_tick']//4-50).clamp_min(0).float())
    context=torch.stack((depth[:,-1].mean((1,2)),memory[:,0],body[:,69],.02*memory[:,1].double()),dim=1)
    q=nominal.double()+body[:,275:304].double()
    raw=net.actor(torch.cat((body,torch.cat([net.encoder(z)for z in depth.split(256)])),1))
    old=law(raw,q,context)
    normal=Independent(Normal(old,saved['log_std'].exp()),1)
    err=float((normal.log_prob(x['raw_action'])-x['old_log_prob']).abs().max())
    assert err<=3.e-4
    moving=context[:,2]>0
    new_start,samples=startup(context[:,0].numpy(),memory[:,0].numpy(),x['slot'].numpy(),
                              x['episode_tick'].numpy(),moving.numpy())
    all_obs,sample=read_all(cache,names)
    guesses,frames=consecutive(all_obs,sample,memory[:,0].numpy(),moving.numpy())
    result=dict(frames=frames,sources=names,feedback_hash=sha(folder/'feedback.onnx'),parent=recipe['base'],logp_error=err)
    for i,d in enumerate(('up','down')):
        a=samples[samples[:,0]==i]
        mask=moving&(x['slot']%2==i)
        r=result[d]=dict(episodes=len(a),decisions=int(mask.sum()),on_reset=quantiles(a[:,1]),
                         late=quantiles(a[:,2]),difference=quantiles(a[:,2]-a[:,1]))
        assert a[:,3].sum()==r['decisions']
        for tag,values in [*guesses.items(),('late_median',torch.from_numpy(new_start)),
                           ('decrease',context[:,1]-.01),('increase',context[:,1]+.01)]:
            alt=context.clone()
            alt[:,1]=values
            y=law(raw,q,alt)
            origin=old
            if tag.startswith('median3_'):
                ref=context.clone()
                ref[:,1]=guesses['median3']
                origin=law(raw,q,ref)
            delta=((y.double()-origin.double())*sign*law.scale)[mask].numpy()
            peak=np.abs(delta).max(1)
            axes={k:dict(rms_rad=float(np.sqrt(np.mean(delta[:,j]**2))),
                        abs_max_rad=float(abs(delta[:,j]).max())) for j,k in enumerate(labels)}
            r[tag]=dict(rms_mrad=float(1000*np.sqrt(np.mean(delta**2))),above_10mrad=int((peak>.01).sum()),
                        maximum_rad=float(peak.max()),axes=axes)
            print(d,tag,r['episodes'],r['decisions'],
                  round(r[tag]['rms_mrad'],3),r[tag]['above_10mrad'],round(float(peak.max()),5),
                  max(axes,key=lambda k:axes[k]['rms_rad']))
    return result


if __name__=='__main__':
    cache=Path('audit/initial_reference')
    if sys.argv[2:]==['--extract']:
        for tag in ('fx','fy'):
            prefix=f'gpu1_ppo_346_{tag}_'
            m=read(Path('upload')/(prefix+'sample.json'))
            for i,w in enumerate(m['windows']):
                p=Path('upload')/(prefix+f'batch{i}.npz')
                assert sha(p)==w['batch']
                with np.load(p) as archive:
                    select_means(tag,i,archive,cache,w['batch'])
    result=analyze(Path(os.environ['G1_EARLY_UPDATE']),Path('audit/f200b_reference'),cache)
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
