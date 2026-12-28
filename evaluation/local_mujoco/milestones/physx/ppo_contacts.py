"""Validate full-rate samples used to attribute PPO updates, including resets inside a decision."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from check_ticks import rebuild_contacts, read, require


def ordered(load, weights, active, terminal, either=False):
    level = np.zeros(active.shape[1],int)
    lanes = np.arange(len(level))
    dwell = np.zeros((len(level),1 if either else 2),int)
    passed = []
    for i,(live,reason) in enumerate(zip(active,terminal)):
        accepting = live & ((reason==0)|(reason>=5)) & (level<10)
        high = load[i,lanes,np.minimum(level,9)] >= .35*weights[i,:,None]
        if either:
            high = high.any(1,keepdims=True)
        dwell = (dwell+1)*high*accepting[:,None]
        ok = (dwell>=8).any(1)
        level += ok
        passed.extend((i,int(k),int(level[k])) for k in np.flatnonzero(ok))
        level[reason>0] = 0
        dwell[ok|(reason>0)] = 0
    return passed


def audit(folder,hardware):
    info = read(folder/'sample.json')
    require(info['joints']==hardware['order_physx'] and info['steps']==420, 'policy mapping')
    lanes = info['lanes']
    totals = Counter()
    histories = []
    for i,win in enumerate(info['windows']):
        p = folder/f'ticks{i}.npz'
        d = folder/f'batch{i}.npz'
        require(sha256(p.read_bytes()).hexdigest()==win['ticks'] and
                sha256(d.read_bytes()).hexdigest()==win['batch'], 'trace hash')
        with np.load(p) as file:
            r = {k:file[k] for k in file.files}
        assert all(np.isfinite(v).all() for v in r.values())
        np.testing.assert_array_equal(r['tick'],np.arange(1,1681)+1680*i)
        r['contact'] = r.pop('contacts')
        r['contact'][:,0] -= 1680*i
        names,normal,vertical,_ = rebuild_contacts(r,info)
        order = [names.index(f'iic_tread_{k}') for k in range(1,11)]
        with np.load(d) as batch:
            terminal,reason = batch['terminal'],batch['reason']
            age = batch['episode_tick']
            duration = np.where(terminal,batch['terminal_tick']-age,4)
            assert (duration>=1).all() and (duration<=4).all()
            reset = (age==0).reshape(-1,lanes)
            expected = (np.arange(4)[None,:,None]<duration.reshape(-1,1,lanes))
            np.testing.assert_array_equal(r['active'],expected.reshape(-1,lanes))
            ends = np.zeros(expected.shape,int)
            a,b = np.where(terminal.reshape(-1,lanes))
            ends[a,duration.reshape(-1,lanes)[a,b]-1,b] = reason.reshape(-1,lanes)[a,b]
        histories.append((normal[:,:,order],vertical[:,:,order],r['weight'],r['active'],ends.reshape(-1,lanes)))
        # The state before each reset and at the start of a window is not part of the preceding tick.
        valid = r['active'].copy()
        valid[::4] &= ~reset
        valid[0] = False
        kp,kd,limit = (np.array(hardware[k],np.float32) for k in
                       ['kp_nm_per_rad','kd_nm_per_rad_s','max_motor_torque_nm'])
        pd = kp*(r['applied'][1:]-r['q'][:-1])-kd*r['dq'][:-1]
        np.testing.assert_allclose(r['requested'][valid],pd[valid[1:]],rtol=1.e-5,atol=2.e-5)
        active = r['active']
        np.testing.assert_allclose(r['torque'][active],np.clip(r['requested'],-limit,limit)[active],
                                   rtol=1.e-5,atol=2.e-5)
        totals.update(active=int(active.sum()),pd=int(valid.sum()),contacts=len(r['contact']),
                      decisions=len(reason),endings=int(terminal.sum()),complete=int((reason==5).sum()))
    normal,vertical,w,active,ends = (np.concatenate(x) for x in zip(*histories))
    original = ordered(normal,w,active,ends,True)
    same = ordered(normal,w,active,ends)
    top = ordered(vertical,w,active,ends)
    for i,win in enumerate(info['windows']):
        n = sum(t//1680==i for t,k,l in original)
        require(win['raw']['reward_sums']['step']==1.5*n, 'support reward mismatch')
    by_dir = lambda rows: dict(Counter(info['directions'][k] for _,k,_ in rows))
    return dict(seed=info['seed'],counts=dict(totals),trainer=by_dir(original),same_foot=by_dir(same),
                vertical=by_dir(top),different_same_tick=len(set(original)^set(same)),
                different_vertical_tick=len(set(same)^set(top)))


if __name__=='__main__':
    print(json.dumps([audit(Path(d),read(Path(sys.argv[1]))) for d in sys.argv[2:]],indent=2))
