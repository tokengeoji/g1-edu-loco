"""Reconstruct the event clock and GAE from frozen native PPO replays, without updating a policy."""
from pathlib import Path
import hashlib
import json
import numpy as np
from ppo_episodes import pitch_overlap


def compact(out,tag,i,sample,batch,ticks):
    """Select signals for the timing audit without retaining frames or unrelated joints."""
    out.mkdir(exist_ok=True)
    a={k:batch[k] for k in ('reward','advantage','value','next_value','returns','episode_tick',
                             'terminal','terminal_tick','slot','reason')}
    assert batch['valid'].all()
    a['command']=batch['critic_input'][:,69]
    for key in ('tick','delay','progress','dwell','destination','knee','active','failed','pitch_pose',
                'before_velocity','weight','load'):
        a[key]=ticks[key]
    a['batch']=sample['windows'][i]['batch']
    a['ticks']=sample['windows'][i]['ticks']
    p=out/f'{tag}{i}.npz'
    with p.open('xb') as f:
        np.savez_compressed(f,**a)
    return p


def trace_delta(delta,done,gamma):
    carry=np.zeros_like(delta[0])
    out=np.empty_like(delta)
    for i in reversed(range(len(delta))):
        carry=delta[i]+(gamma*.95)*np.where(done[i],0.,carry)
        out[i]=carry
    return out


def leg_events(active,failed,reset,touch):
    gap=np.full(touch.shape[1:],20,dtype=int)
    out=np.zeros_like(touch)
    for i,row in enumerate(touch):
        if i%4==0:
            gap[reset[i//4]]=20
        live=active[i,:,None]&~failed[i,:,None]
        out[i]=row&live&(gap>=20)
        gap=np.where(row&live,0,gap+live)
    return out


def load_cuts(directory,tag,info):
    assert info['directions']==['up','down']*7 and len(info['windows'])==2
    parts=[]
    for i,m in enumerate(info['windows']):
        with np.load(directory/f'{tag}{i}.npz',allow_pickle=False) as z:
            assert m['batch']==str(z['batch']) and m['ticks']==str(z['ticks'])
            parts.append({k:z[k] for k in z.files if k not in ('batch','ticks')})
    return {k:np.concatenate([p[k]for p in parts])for k in parts[0]}


def timeline(z):
    shape=(-1,14)
    dur=np.where(z['terminal'],z['terminal_tick']-z['episode_tick'],4).reshape(shape)
    assert (dur>=1).all() and (dur<=4).all()
    active=(np.arange(4)[None,:,None]<dur[:,None,:]).reshape(shape)
    assert np.array_equal(active,z['active'])
    reason=z['reason'].reshape(shape)
    assert np.array_equal(reason>0,z['terminal'].reshape(shape))
    done=np.zeros_like(active,dtype=int)
    step,j=np.where(reason)
    done[4*step+dur[step,j]-1,j]=reason[step,j]
    assert np.array_equal(done==1,z['failed']&active)
    reset=z['episode_tick'].reshape(shape)==0
    assert reset[0].all() and np.array_equal(reset[1:],reason[:-1]>0)
    return active,done,reset


def stair_events(z,info,active,done,reset):
    """The trainer records progress just before judging each accepted physics tick."""
    names=sorted({name for names,_ in info['terrain'] for name in names})
    order=np.asarray([names.index(f'iic_tread_{i}') for i in range(1,11)])
    level=z['progress']
    dwell=z['dwell']
    alive=active&((done==0)|(done>=5))
    walk=alive&(level<10)
    t,j=np.indices(active.shape)
    per_foot=z['load'][t,j,order[np.minimum(level,9)]] >= .35*z['weight'][...,None]
    supported=per_foot.any(-1)
    candidate=(dwell+1)*supported
    advanced=walk&(candidate>=8)
    next_level=level+advanced
    next_dwell=np.where(advanced,0,np.where(walk,candidate,dwell))
    fresh=np.zeros_like(active)
    fresh[::4]=reset
    assert np.all(level[fresh]==0) and np.all(dwell[fresh]==0)
    same=active[1:]&~fresh[1:]
    np.testing.assert_array_equal(next_level[:-1][same],level[1:][same])
    np.testing.assert_array_equal(next_dwell[:-1][same],dwell[1:][same])
    t,j=np.where(advanced)
    assert np.all(t>=7)
    index=t[:,None]-np.arange(8)
    assert np.all(level[index,j[:,None]]==level[t,j,None])
    assert np.all(walk[index,j[:,None]]&supported[index,j[:,None]])
    single=per_foot[index,j[:,None]].all(1).any(1)
    changed=np.zeros_like(advanced)
    changed[t,j]=~single
    return advanced,changed


def validate_gae(z):
    """Infer which of the two supported discounts generated the archive, independently of run labels."""
    out={}
    for gamma in (1.,.99):
        diff=[]
        for k in range(2):
            def get(v):
                return z[v].reshape(2,420,14)[k]
            v=get('value')
            done=get('terminal')
            delta=get('reward')+gamma*np.where(done,0.,get('next_value'))-v
            adv=trace_delta(delta,done,gamma)
            err=lambda x:float(abs(x).max())
            diff.append(max(err(adv-get('advantage')),err(adv+v-get('returns'))))
        out[str(gamma)]=diff
    selected=[float(a)for a,x in out.items() if max(x)<1.e-5]
    assert len(selected)==1,out
    return selected[0],out


def is_previous_target(z,active):
    delay=z['delay'][:,:,0]
    assert delay.min()>=0 and delay.max()<=4
    np.testing.assert_array_equal(delay,np.repeat(delay[::4],4,0))
    sub=np.arange(len(active))[:,None]%4
    return sub<delay


def summary(z,info,geometry):
    active,done,reset=timeline(z)
    np.testing.assert_array_equal(z['tick'],np.arange(1,3361))
    gamma,errors=validate_gae(z)
    pitch=pitch_overlap(geometry,info,z['pitch_pose'])
    hit=leg_events(active,z['failed'],reset,z['knee']|pitch)
    steps,alternating=stair_events(z,info,active,done,reset)
    before=is_previous_target(z,active)
    foot=hit.sum(2)
    out={'seed':info['seed'],'gamma':gamma,'replay_error':errors,'alternating':int(alternating.sum())}
    for i,m in enumerate(info['windows']):
        raw=m['raw']
        sl=slice(i*1680,(i+1)*1680)
        assert 1.5*steps[sl].sum()==raw['reward_sums']['step']
        assert hit[sl].sum((0,1)).tolist()==raw['leg_collision_events_lr']
        assert -.5*foot[sl].sum()==raw['reward_sums']['leg_collision']
    # Match the whole 420 x 14 normalizer on each side of the update boundary.
    def d(x):
        return x.reshape(840,14)
    def per_decision(x):
        return x.reshape(840,4,14).sum(1)
    adv=d(z['advantage']).astype(float)
    centered=adv-adv.reshape(2,-1).mean(1).repeat(420)[:,None]
    tail=np.zeros_like(adv)
    for i in (0,420):
        row=slice(i,i+420)
        tail[row]=trace_delta(-.5*per_decision(foot)[row],d(z['terminal'])[row],gamma)
    def collect(events,select):
        a,j=np.where((events>0)&select)
        n=events[a,j].astype(int)
        idx=a//4
        where=idx,j
        early=before[a,j]
        lag=z['delay'][a,j,0]
        current=adv[where]
        signed=centered[where]
        def count(test):
            return int(n[test].sum())
        return dict(events=int(n.sum()),before_new=count(early),on_or_after=count(~early),
                    whole_delay=count(lag==4),substep=[count(a%4==k)for k in range(4)],
                    delay=[count(lag==k)for k in range(5)],
                    positive_gae=count(current>0),positive_centered=count(signed>0),
                    early_positive_centered=count(early&(signed>0)),
                    positive_reward=count(d(z['reward'])[where]>0),
                    simultaneous=count((per_decision(steps)[where]>0)&(per_decision(foot)[where]>0)),
                    same_tick=count(steps[a,j]&(foot[a,j]>0)),
                    gae_sum=float((current*n).sum()),leg_gae_sum=float((tail[where]*n).sum()),
                    where_removing_leg_flips_fixed_sign=count((signed<=0)&(signed>tail[where])))
    for i,direction in enumerate(('up','down')):
        select=np.broadcast_to(np.arange(14)[None,:]%2==i,active.shape)
        m=d(z['command'])>0
        eligible=select[::4]&m
        entry=out[direction]=dict(decisions=int(eligible.sum()),live_ticks=int((active&select).sum()),
              live_pre_ticks=int((active&before&select).sum()),leg=collect(foot,select),step=collect(steps,select),
              left=collect(hit[...,0],select),right=collect(hit[...,1],select))
        for name,delta in [('leg',-.5*foot),('step',1.5*steps),('both',1.5*steps-.5*foot)]:
            signal=per_decision(delta*before)[eligible]
            gae=adv[eligible]
            entry[name+'_immediate']=dict(n=int(np.count_nonzero(signal)),
                positive=int((signal>0).sum()),sum=float(signal.sum()),
                variance=float(gae.var()),variance_without=float((gae-signal).var()))
    return out


def evaluate(source,geometry,cache,extract=False):
    out=dict(sha256={geometry.name:hashlib.sha256(geometry.read_bytes()).hexdigest()})
    for tag in ('fx','fy'):
        prefix=f'gpu1_ppo_346_{tag}_'
        f=source/(prefix+'sample.json')
        info=json.loads(f.read_bytes())
        out['sha256'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        assert info['seed']==(31003 if tag=='fx' else 31004)
        assert info['test']['feedback']=='gpu1_physxfit_200'
        for i,meta in enumerate(info['windows']):
            b,t=[source/(prefix+k+str(i)+'.npz')for k in ('batch','ticks')]
            out['sha256'].update({b.name:meta['batch'],t.name:meta['ticks']})
            if extract:
                for p in (b,t):
                    assert hashlib.sha256(p.read_bytes()).hexdigest()==out['sha256'][p.name]
                with np.load(b)as batch,np.load(t)as ticks:
                    compact(cache,tag,i,info,batch,ticks)
        z=load_cuts(cache,tag,info)
        out[tag]=summary(z,info,json.loads(geometry.read_bytes()))
    return out


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,default=Path('upload'))
    parser.add_argument('--extract',action='store_true')
    args=parser.parse_args()
    report=evaluate(args.source,args.source/'gpu1_observed_346_geometry.json',args.cache,args.extract)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for seed in ('fx','fy'):
        for kind in ('up','down'):
            s=report[seed][kind]
            print(seed,kind,s['decisions'],s['live_pre_ticks'],s['live_ticks'])
            for event in ('step','leg'):
                print(event,[s[event][key] for key in ('events','before_new','whole_delay','positive_centered',
                          'positive_reward','simultaneous','same_tick','where_removing_leg_flips_fixed_sign')])
            print([round(s[k+'_immediate']['variance_without']/s[k+'_immediate']['variance']-1.,6)
                   for k in ('step','leg','both')])
