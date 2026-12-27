"""Independent restart, sampling, ranking and cost checks for velocity-aware roll training."""
import io
import json

import numpy as np

from strict import episode


def verify(directory, stream, state, prior, rows):
    center = np.asarray(prior['center'])
    sigma = np.asarray(prior['sigma'])
    init = np.array(json.loads((directory/'source/initial.json').read_text())['theta'])
    fields = np.array([22,*range(32,42)])
    free = np.array([.012,.002,.0025,.003,.005,.007,.007,.012,.002,.003,.0025])
    flex = state.get('tune_flex',False)
    if flex:
        assert state['update']>=601
        fields = np.r_[fields,20]
        free = np.r_[free,.005]
    lower,upper = init[fields]-3*free, init[fields]+3*free
    lower[[0,7]] = 0.
    i = state['update']
    assert i == prior['update']+1 and i>=401 and state['base']==prior['base']
    if i==401:
        assert state['parent']=='71cac944955fb4d762aec6f8eb90faded663a8db7a272def47df6810cfa723ee'
        cfg = json.loads((directory/'source/cap.json').read_text())
        assert cfg['theta']==prior['center'] and cfg['base']==state['base']
    elif i==571:
        assert state['parent']=='ce2c5f1d4eedead87ddae103726b6775e062ede21522cbef3e0c5d28fd4df35a'
        assert state['sources'].keys()==prior['sources'].keys()|{'support_geometry.py'}
        for k in prior['sources']:
            if k!='refine.py':
                assert prior['sources'][k]==state['sources'][k]
    elif i==601 and flex:
        assert state['parent']=='36c5d3a63ef73aa322a0f61006f070e19569a4477b9264c915f221bd66028f70'
        assert state['sources'].keys()==prior['sources'].keys()
        assert all(state['sources'][k]==v for k,v in prior['sources'].items() if k!='refine.py')
        assert sigma.shape==(11,) and center[20]==init[20]
        sigma = np.r_[sigma,.005]
    else:
        assert flex==prior.get('tune_flex',False)
        assert state['sources']==prior['sources']
    assert ('finish_bonus' in state)==(i>=571)
    gen = np.random.default_rng()
    gen.bit_generator.state = prior['rng']
    for j,(a,b) in enumerate(((.40,.43),(.43,.48),(.48,.56),(.56,.70),(.40,.55),(.55,.70))):
        v=.5 if (i+j)%7 else (.45 if i%2 else .55)
        expect=dict(direction='DOWN' if j<4 else 'UP',index=20000+6*i+j,seed=int(gen.integers(1,2**30)),
                    dist_to_first_step_m=float(gen.uniform(a,b)),initial_y_m=float(gen.uniform(-.1,.1)),
                    initial_yaw_deg=0.,speed=v)
        assert state['starts'][j]==expect
    proposals = np.tile(center,(6,1))
    assert sigma.shape==fields.shape==free.shape
    noise = gen.standard_normal((3,len(fields)))
    for t,r in enumerate([noise[0],noise[1],-noise[0],-noise[1],noise[2]],1):
        proposals[t,fields] = np.clip(center[fields]+sigma*r,lower,upper)
    if not np.array_equal(center,init):
        proposals[-1]=init
    assert gen.bit_generator.state==state['rng']
    np.testing.assert_array_equal(proposals,state['pop'])
    values = np.zeros((6,6))
    for k,v in enumerate(rows):
        j,c = divmod(k,6)
        assert v['slot']==j
        r=v['record']
        f=stream.extractfile(f"u{i:06d}/"+r['id']+'.npz')
        with np.load(io.BytesIO(f.read()),allow_pickle=False) as z:
            rec=episode(z,r)
            assert json.loads(json.dumps(rec,allow_nan=False))==v['summary']
            q,dq,tau=np.split(z['state'],3,axis=1)
            q0,q1,e0,e1,vmax,tmax=z['bounds']
            slack=np.minimum(q-np.maximum(q0,e0), np.minimum(q1,e1)-q)
            gap=float(np.min(slack[:,25:29]))
            bad=(np.min(slack,axis=1)<0)|(abs(dq)>vmax).any(1)|(abs(tau)>tmax).any(1)
            first=min([r['duration']+1.,*[a['first_s'] for a in rec['contacts'].values()]])
            if bad.any():
                first=min(first,(1+np.flatnonzero(bad)[0])/r['hz'])
            clean=sum(t/r['hz']<first for t in rec['ticks'])
            valid=bool(rec['safe'] and rec['vertical_support'])
            assert valid==v['safe'] and gap==v['ankle_margin'] and clean==v['clean']
            paid=valid
            assert valid==state['safe'][j][c]
            if i>=571:
                from support_geometry import validate
                surface=validate(z) if valid else None
                assert surface==v['top_check']
                paid=bool(surface and surface['level']==10 and not surface['contact'] and surface['landing'])
                assert paid==v['finish_bonus']==state['finish_bonus'][j][c]
            score=60*paid+4*clean+rec['level']+4*(r['outcome']=='complete')+max(-2,min(1,30*gap))
            edu_excess=max(0.,float((q-e1).max()),float((e0-q).max()))
            assert edu_excess==r['edu_max']
            score-=min(6,rec['leg_events'])+min(4.,100*edu_excess)+min(2.,5*abs(rec['vx']-r['speed']))
            values[j,c]=score
    np.testing.assert_allclose(values,state['scores'],atol=1.e-12,rtol=0)
    # Use the recorded float order after the independent arithmetic check to resolve ties.
    pairs=np.array(state['scores']).reshape(6,3,2).mean(2)
    objectives=pairs.mean(1)+.35*np.min(pairs,axis=1)
    np.testing.assert_array_equal(objectives,state['objectives'])
    best=proposals[np.argsort(objectives)[-2:]][:,fields]
    new=center.copy()
    new[fields]=np.clip(center[fields]*.8+best.mean(0)*.2,lower,upper)
    np.testing.assert_allclose(new,state['center'],atol=1.e-14,rtol=0)
    np.testing.assert_allclose(np.maximum(free*.18,sigma*.85+best.std(0)*.15),state['sigma'],atol=1.e-14,rtol=0)
    return dict(decisions=sum(v['record']['frames'] for v in rows),
                changed=sum(v['record']['corrected'] for v in rows),
                max_error=max(v['record']['feedback_error'] for v in rows))
