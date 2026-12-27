"""Local simulation only, cross-entropy search on the frozen policy residual."""
import json,sys,os,hashlib
from pathlib import Path
import multiprocessing as mp
import numpy as np
import raw_eval as env
import strict


def evaluate(args):
    tag,theta,ep=args
    env.mode='training'
    env.base=[ep]
    r=env.trial(('gpu1_u346',ep['direction'],ep['index'],.5,.18,.29,10,1), theta=theta, variant=tag+"_")
    with np.load(Path('output/training')/(r['id']+'.npz'),allow_pickle=False) as z:
        a=strict.episode(z,r)
    first=min([e['first_s'] for e in a['contacts'].values()]+[r['duration']])
    if r['first_violation']:
        first=min(first,r['first_violation'][0])
    clean_steps=sum(t<first for t in r['passed'])
    score=(4.*clean_steps+1.0*a['level']+5.*(a['outcome']=='complete')+60.*a['safe']
           -1.5*min(a['leg_events'],6)-3.*min(1.,sum(r['count'])/25)
           -3.*min(1.,r['edu_max']/.02)-4.*(r['outcome']=='timeout'))
    return dict(tag=tag,score=score,clean_steps=clean_steps,summary=a,record=r)


def main():
    rng=np.random.default_rng(2712257)
    mu=np.zeros(10)
    initial=np.array([.042,.055,.05,.055,.08,.07,.06,.08,.075,.045])
    sigma=initial.copy()
    Path('output/training').mkdir(parents=True,exist_ok=False)
    with mp.get_context('fork').Pool(int(sys.argv[1])) as pool,open('output/rollouts.jsonl','x') as log,open('output/search.jsonl','x') as history:
        for gen in range(int(sys.argv[2])):
            # Fresh training starts distinct from the fixed comparison panel.
            eps=[]
            for j in range(3):
                eps.append(dict(direction='UP',index=1001+gen*3+j,seed=int(rng.integers(2**30)),
                        dist_to_first_step_m=float(.4+.1*j+rng.uniform(.005,.095)),initial_y_m=float(rng.uniform(-.1,.1))))
            pop=np.clip(mu+sigma*rng.standard_normal((16,10)),-2.5*initial,2.5*initial)
            pop[0]=mu
            pop[1]=0.
            tasks=[(f'g{gen:03d}p{i:02d}',v,ep) for i,v in enumerate(pop) for ep in eps]
            values=[]
            for row in pool.imap(evaluate,tasks):
                log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
                values.append(row)
            scores=np.array([v['score'] for v in values]).reshape(len(pop),-1)
            reward=scores.mean(1)+.25*scores.min(1)
            elite=pop[reward.argsort()[-4:]]
            mu=.25*mu+.75*elite.mean(0)
            sigma=np.maximum(.28*initial,.45*sigma+.55*elite.std(0))
            best=int(reward.argmax())
            history.write(json.dumps(dict(generation=gen,starts=eps,pop=pop.tolist(),scores=scores.tolist(),
                           best=best,mu=mu.tolist(),sigma=sigma.tolist()))+'\n');history.flush()
            print(gen,round(reward[0],2),round(reward[1],2),round(reward[best],2),
                  max(row['clean_steps'] for row in values),sum(row['summary']['safe'] for row in values),flush=True)


if __name__=='__main__':
    main()
