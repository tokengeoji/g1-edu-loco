"""Compare short, fresh PPO windows under matched delays, contacts and start states."""
from collections import Counter
from pathlib import Path
import json

import numpy as np
from check_ticks import read, require
from ppo_contacts import audit


def measure(folder, hw):
    meta = read(folder/'sample.json')
    verified = audit(folder,hw)
    tally = {d:Counter() for d in ('up','down')}
    starts, first, first_delay = meta['initial'], [], []
    lo,hi = np.array(hw['position_trip_urdf_bounds_rad']).T
    signal = []
    for i,w in enumerate(meta['windows']):
        with np.load(folder/f'batch{i}.npz') as z:
            b = {name:z[name].reshape(420,14) for name in ('reward','reason')}
        with np.load(folder/f'ticks{i}.npz') as z:
            active = z['active']
            q = z['q']
            c = z['contacts']
            nonfoot = np.zeros_like(active)
            ticks,lanes = c[(c[:,2]>=2)&(c[:,5]>0),:2].astype(int).T
            nonfoot[ticks-1-i*1680,lanes] = True
            flags = dict(urdf=(q<lo)|(q>hi),
                         edu=(q<hw['position_lower_rad'])|(q>hw['position_upper_rad']),
                         speed=np.abs(z['dq'])>hw['max_speed_rad_s'],
                         torque=np.abs(z['torque'])>hw['max_motor_torque_nm'])
            hits = {k:np.any(v,axis=2)&active for k,v in flags.items()}
            hits['nonfoot'] = nonfoot
            hits['any'] = np.logical_or.reduce(list(hits.values()))
            for d,s in tally.items():
                take = np.array(meta['directions'])==d
                s.update({k:int(v[:,take].sum()) for k,v in hits.items()})
                s['active'] += int(active[:,take].sum())
                s['reward'] += float(b['reward'][:,take].sum(dtype=np.float64))
                s['decisions'] += int(420*take.sum())
                dirs = w['raw']['directions'][d]
                assert int((b['reason'][:,take]==5).sum())==dirs['completions']
                s['complete'] += dirs['completions']
                s['episodes'] += dirs['episodes']
                s['exit'] += dirs['failures']['course_exit']
                s['fall'] += dirs['failures']['fall']
            signal.append((b['reason'],b['reward'],z['delay'][::4,:,0],hits['any'].reshape(420,4,14).any(1)))
    reason,reward,delay,violation = (np.concatenate(col) for col in zip(*signal))
    for lane,d in enumerate(meta['directions']):
        ends = np.flatnonzero(reason[:,lane])
        stop = int(ends[0])+1 if len(ends) else len(reason)
        first.append((d,int(reason[stop-1,lane]),float(reward[:stop,lane].sum(dtype=np.float64)),
                      bool(violation[:stop,lane].any())))
        first_delay.append(delay[:stop,lane])
    for d,s in tally.items():
        a = [r for r in first if r[0]==d]
        s.update(first_complete=sum(r[1]==5 for r in a),first_censored=sum(r[1]==0 for r in a),
                 first_violation=sum(r[3] for r in a),first_reward=sum(r[2] for r in a),
                 steps=verified['trainer'].get(d,0))
    leg = sum(sum(w['raw']['leg_collision_events_lr']) for w in meta['windows'])
    return (dict(test=meta['test'],seed=meta['seed'],leg_events=leg,checked=verified,by_direction=tally),
            (starts,first_delay,meta['material_hash'],meta['material_offset']))


def matches(a,b):
    init,delay,digest,offset = a
    init2,delay2,digest2,offset2 = b
    require(init==init2 and digest==digest2 and offset==offset2, 'unmatched initial state')
    n = 0
    for r,s in zip(delay,delay2):
        m = min(len(r),len(s))
        require(np.array_equal(r[:m],s[:m]),'action delay sequence')
        n += m
    return n


if __name__=='__main__':
    hardware=read(Path('boundary/gpu1_u1250/after1/hardware.json'))
    held = {}
    seen = {}
    out = {}
    design = dict(c=(31003,'parent'),d=(31003,'pooled'),e=(31003,'by_direction'),
                  f=(31004,'by_direction'),g=(31004,'pooled'),h=(31004,'parent'),i=(31003,'parent'))
    for tag in design:
        item,state = measure(Path('physx/roll_u1250'+tag),hardware)
        policy = item['test']
        arm = policy['arm']
        seed = item['seed']
        require((seed,arm)==design[tag] and policy==seen.setdefault(arm,policy),'fit repeat mismatch')
        if seed in held:
            item['matched_delay_decisions'] = matches(state,held[seed])
        else:
            held[seed]=state
        out[tag]=item
    assert len(seen)==3 and len(held)==2
    # Compare the repeated baseline by content. The PhysX contact stream may be permuted.
    a,b = [Path('physx/roll_u1250'+s) for s in ('c','i')]
    for i in range(2):
        assert (a/f'batch{i}.npz').read_bytes()==(b/f'batch{i}.npz').read_bytes()
        with np.load(a/f'ticks{i}.npz') as x, np.load(b/f'ticks{i}.npz') as y:
            assert set(x.files)==set(y.files)
            for k in x.files:
                r,s = x[k],y[k]
                if k=='speed_force':
                    np.testing.assert_allclose(r,s,atol=1.e-12,rtol=0.)
                    continue
                if k=='contacts':
                    r,s = [t[np.lexsort(t.T[::-1])] for t in (r,s)]
                np.testing.assert_array_equal(r,s)
    print(json.dumps(out,indent=2,allow_nan=False))
