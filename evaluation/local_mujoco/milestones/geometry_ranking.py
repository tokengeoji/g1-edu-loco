"""What would removing only the unsupported finish bonus have changed on recorded CEM batches?"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile

import numpy as np

from support_geometry import validate
from verify_ticks import require


def digest(data):
    return hashlib.sha256(data).hexdigest()


def objective(scores):
    groups=scores.reshape(6,3,2).mean(2)
    return groups.mean(1)+.35*groups.min(1)


def block(start):
    root=Path('refine')
    tar=root/'archive'/f'block-{start:06d}-{start+9:06d}.tar'
    proof=json.loads(tar.with_suffix('.verified.json').read_text())
    require(proof['verified'] and proof['episodes']==360 and proof['first']==start,'archive receipt')
    out=[]
    with tarfile.open(tar) as f:
        for n in range(start,start+10):
            name=f'update-{n:06d}.json'
            data=f.extractfile(name).read()
            require(data==(root/'records'/name).read_bytes(),'checkpoint')
            state=json.loads(data)
            require(state['update']==n and state['parent']==digest((root/'records'/f'update-{n-1:06d}.json').read_bytes()),
                    'continuation')
            prefix=f'u{n:06d}/'
            buf=f.extractfile(prefix+'rollouts.jsonl').read()
            require(digest(buf)==state['rollout_sha256'],'rollouts')
            rows=list(map(json.loads,buf.splitlines()))
            require(len(rows)==36,'population')
            scores=np.array(state['scores'])
            old=np.array(state['safe'],dtype=bool)
            require(scores.shape==old.shape==(6,6),'shape')
            new=old.copy()
            events=defaultdict(Counter)
            for k,v in enumerate(rows):
                s,j=divmod(k,6)
                r=v['record']
                require(v['safe']==old[s,j] and v['score']==scores[s,j] and v['slot']==s,'rollout score')
                require(r['speed']==state['starts'][j]['speed'] and r['di']==state['starts'][j]['direction'],
                        'start order')
                g=events[r['di']+'_'+format(r['speed'],'.2f')]
                g['n']+=1
                if not v['safe']:
                    continue
                g['bonus']+=1
                raw=f.extractfile(prefix+r['id']+'.npz').read()
                require(digest(raw)==r['sha256'],'raw archive')
                with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                    a=validate(z)
                new[s,j]=a['geometry'] and a['landing'] and not a['contact']
                if new[s,j]:
                    g['confirmed']+=1
                else:
                    g['excluded']+=1
                    if not a['geometry']:
                        g[f"missing_{a['level']+1}"]+=1
                    if not a['landing']:
                        g['landing']+=1
                    if a['contact']:
                        g['body']+=1
            prev=objective(scores)
            np.testing.assert_allclose(prev,state['objectives'],atol=1.e-12,rtol=0)
            delta=60*(old&~new)
            if n>=571:
                np.testing.assert_array_equal(new,state['finish_bonus'])
                # Report the same two rankings even after the rule is in effect.
                prev,alt=objective(scores+delta),prev
            else:
                alt=objective(scores-delta)
            orig=np.argsort(prev)[-2:]
            other=np.argsort(alt)[-2:]
            out.append((events,Counter(updates=1,affected=int((old!=new).any()),
                                      changed_winner=int(orig[-1]!=other[-1]),
                                      changed_elite=int(set(orig)!=set(other)),
                                      center_before=int(old[0].sum()),center_after=int(new[0].sum()))))
    require(digest(data)==proof['checkpoint'],'last checkpoint')
    return out


def report(lo,hi):
    require(lo>=401 and lo%10==1 and hi%10==0 and lo<=hi,'window')
    evidence=Counter()
    groups=defaultdict(Counter)
    for n in range(lo,hi+1,10):
        for stats,counts in block(n):
            evidence.update(counts)
            for k,r in stats.items():
                groups[k].update(r)
        print('verified',n,n+9,flush=True,file=sys.stderr)
    return dict(first=lo,last=hi,total=evidence,groups=groups)


if __name__=='__main__':
    print(json.dumps(report(*map(int,sys.argv[1:])),indent=2,sort_keys=True,allow_nan=False))
