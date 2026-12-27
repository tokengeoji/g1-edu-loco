"""A local, resumable cross-entropy experiment on a frozen mean policy."""
from pathlib import Path
import hashlib
import json
import multiprocessing as mp
import sys
import time
import numpy as np
import raw_eval as env
import strict


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(item):
    update,slot,theta,start,cap=item
    env.base=[start]
    env.mode=f'u{update:06d}'
    args=('gpu1_u346',start['direction'],start['index'],start['speed'],.18,.29,10,1)
    variant=f'u{update:06d}p{slot:02d}_'
    if cap:
        from roll_training import trial
        r=trial(args,theta,variant)
    else:
        r=env.trial(args,theta=theta,variant=variant)
    path=Path('output')/env.mode/(r['id']+'.npz')
    with np.load(path,allow_pickle=False) as z:
        a=strict.episode(z,r)
        q,dq,tau=np.split(z['state'],3,axis=1)
        lo,hi,edulo,eduhi,speed,torque=z['bounds']
        # Continuous tie breaking below the fixed physical limits.
        margin=np.minimum(q-np.maximum(lo,edulo),np.minimum(hi,eduhi)-q)
        ankle=float(margin[:,25:29].min())
        invalid=((margin<0)|(abs(dq)>speed)|(abs(tau)>torque)).any(axis=1)
    first=min([v['first_s'] for v in a['contacts'].values()]+[r['duration']+1.])
    if invalid.any():
        first=min(first,(1+int(invalid.argmax()))/r['hz'])
    clean=sum(t/r['hz']<first for t in a['ticks'])
    safe=a['safe'] and a['vertical_support'] is True
    score=(60.*safe+4.*clean+a['level']+4.*(r['outcome']=='complete')
           -min(6,a['leg_events'])-min(4.,100*r['edu_max'])
           +float(np.clip(30*ankle,-2,1))-min(2.,5*abs(a['vx']-r['speed'])))
    return dict(slot=slot,score=score,safe=safe,clean=clean,ankle_margin=ankle,
                record=r,summary=a)


def starts(rng,u):
    # Sample difficult approaches more often, retaining both directions at each update.
    bands=((.40,.43),(.43,.48),(.48,.56),(.56,.70),(.40,.55),(.55,.70))
    points=[]
    for i,(lo,hi) in enumerate(bands):
        v=.5
        if (u+i)%7==0:
            v=.45 if u%2 else .55
        points.append(dict(direction='DOWN' if i<4 else 'UP',index=20000+6*u+i,
                           seed=int(rng.integers(1,2**30)),dist_to_first_step_m=float(rng.uniform(lo,hi)),
                           initial_y_m=float(rng.uniform(-.1,.1)),initial_yaw_deg=0.,speed=v))
    return points


def main():
    workers,start,through=map(int,sys.argv[1:4])
    cap=sys.argv[4:]==['--roll-cap']
    if (sys.argv[4:] and not cap) or (cap and start<401):
        raise ValueError('unknown option or incompatible local parent')
    if not (1<=workers<=32 and 1<=start<=through):
        raise ValueError('arguments')
    root=Path('output')
    root.mkdir(exist_ok=True)
    recipe=json.loads(Path('source/initial.json').read_text())
    initial=np.asarray(recipe['theta'])
    if initial.shape!=(42,) or recipe['base']!=json.load(open('gpu1_u346/meta.json'))['pt_sha256']:
        raise ValueError('parent identity')
    rng=np.random.default_rng(2712265)
    fields=np.r_[22,32:42]
    scale=np.array([.012,.002,.0025,.003,.005,.007,.007,.012,.002,.003,.0025])
    lower,upper=initial[fields]-3*scale,initial[fields]+3*scale
    lower[[0,7]]=0.
    sigma=scale.copy()
    center=initial.copy()
    sources={p.name:sha(p) for p in sorted(Path('source').glob('*.py'))}
    if cap:
        for name in ('cap.json','dynamic.json','dynamic.onnx'):
            sources[name]=sha(Path('source')/name)
    parent=sha(Path('source/initial.json'))
    if start>1:
        prior=root/f'update-{start-1:06d}.json'
        ck=json.loads(prior.read_text())
        if cap and start==401:
            frozen=json.loads(Path('source/cap.json').read_text())
            assert sha(prior)=='71cac944955fb4d762aec6f8eb90faded663a8db7a272def47df6810cfa723ee'
            assert ck['center']==frozen['theta'] and ck['base']==frozen['base']
            assert frozen['training_checkpoint']==sha(prior) and ck['update']==400
            assert ck['sources']['residual.py']==sources['residual.py']
        elif ck['sources']!=sources or ck['base']!=recipe['base'] or ck['update']!=start-1:
            raise ValueError('resume mismatch')
        center=np.asarray(ck['center'])
        sigma=np.asarray(ck['sigma'])
        rng.bit_generator.state=ck['rng']
        parent=sha(prior)
    with mp.get_context('fork').Pool(workers) as pool:
        for u in range(start,through+1):
            folder=root/f'u{u:06d}'
            folder.mkdir(exist_ok=False)
            tick=time.monotonic()
            eps=starts(rng,u)
            pop=np.tile(center,(6,1))
            noise=rng.standard_normal((3,len(fields)))
            pop[1:,fields]=np.clip(center[fields]+sigma*np.vstack((noise[:2],-noise[:2],noise[2])),lower,upper)
            if not np.array_equal(center,initial):
                pop[-1]=initial
            jobs=[(u,j,theta,ep,cap) for j,theta in enumerate(pop) for ep in eps]
            with (folder/'rollouts.jsonl').open('x') as output:
                rows=[]
                for row in pool.imap(evaluate,jobs):
                    output.write(json.dumps(row,allow_nan=False)+'\n')
                    output.flush()
                    rows.append(row)
            scores=np.array([r['score'] for r in rows]).reshape(len(pop),-1)
            groups=scores.reshape(len(pop),3,2).mean(2)
            objective=groups.mean(1)+.35*groups.min(1)
            elite=pop[np.argsort(objective)[-2:]][:,fields]
            center[fields]=np.clip(.8*center[fields]+.2*elite.mean(0),lower,upper)
            sigma=np.maximum(.18*scale,.85*sigma+.15*elite.std(0))
            counts=np.array([r['safe'] for r in rows]).reshape(len(pop),6)
            state=dict(update=u,base=recipe['base'],parent=parent,sources=sources,center=center.tolist(),
                       sigma=sigma.tolist(),rng=rng.bit_generator.state,starts=eps,pop=pop.tolist(),
                       objectives=objective.tolist(),scores=scores.tolist(),safe=counts.tolist(),
                       rollout_sha256=sha(folder/'rollouts.jsonl'),seconds=time.monotonic()-tick)
            p=root/f'update-{u:06d}.json'
            if p.exists():
                raise FileExistsError(p)
            tmp=p.with_suffix('.part')
            tmp.write_text(json.dumps(state,sort_keys=True,allow_nan=False)+'\n')
            tmp.rename(p)
            parent=sha(p)
            print(u,round(state['seconds'],2),int(counts.sum()),int(counts[0,:4].sum()),
                  int(counts[0,4:].sum()),round(objective[0],2),parent,flush=True)


if __name__=='__main__':
    main()
