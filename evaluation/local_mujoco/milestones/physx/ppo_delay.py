"""Match each native policy command to the physical ticks that actually received it."""
from pathlib import Path
import json
import numpy as np


def cycle(age,reason,active,lag,cmd):
    """Complete command windows. Exclude cuts, episode boundaries and the waiting command."""
    assert age.shape==reason.shape==lag.shape==cmd.shape and age.ndim==2
    assert active.shape==(4*len(age),age.shape[1])
    assert ((0<=lag)&(lag<=4)).all()
    future=np.roll(lag,-1,axis=0)
    mask=(age>0)&(cmd>0)&(reason==0)
    mask[[0,-1]]=False
    assert np.all(np.roll(age,-1,axis=0)[mask]==age[mask]+4)
    assert active[::4][mask].all() and active[4::4][mask[:-1]].all()
    # One decision may cover no ticks if its entire four-tick span uses the
    # preceding command and the next decision becomes effective immediately.
    duration=4+future-lag
    assert np.array_equal(duration==0,(lag==4)&(future==0))
    return mask,duration


def rates(mask,demand,estimate,uncertainty,cap):
    real=np.abs(demand[mask])>cap
    error=np.abs(estimate[mask]-demand[mask])
    out=dict(commands=int(mask.sum()),actual_axis_ticks=int(real.sum()),
             actual_commands=int(real.any(1).sum()),exceeds_sensor_bound=int((error>uncertainty+3.e-5).any(1).sum()),
             error_total_nm=float(error.sum()),max_error_nm=float(error.max(initial=0.)))
    for bound,offset in [('certain_if_current',-uncertainty),('estimate',0.),('possible_if_current',uncertainty)]:
        predicted=(np.abs(estimate[mask])+offset)>cap
        out[bound]=dict(hit=int((real&predicted).sum()),miss=int((real&~predicted).sum()),
                        false_alarm=int((~real&predicted).sum()))
    return out


def analyze(b,t,hw):
    a=np.array
    order=a(hw['actor_indices'])
    sign=a(hw['actor_to_physx_sign'])
    nom=a(hw['q_default_rad'])
    scale=a(hw['action_scale_rad'])
    lo,hi=[a(hw[k])for k in ('position_lower_rad','position_upper_rad')]
    kp,kd,cap=[a(hw[k])for k in ('kp_nm_per_rad','kd_nm_per_rad_s','max_motor_torque_nm')]
    assert hw['physics_hz']==200 and hw['policy_hz']==50 and hw['max_target_delta_rad_per_20ms'] is None
    shape=t['active'].shape
    nt,n=shape
    assert shape==(1680,14) and b['valid'].all()
    def data(k):
        return b[k].reshape(nt//4,n,*b[k].shape[1:])
    obs=data('critic_input')[:,:,:768]
    u=data('raw_action')
    pos=obs[:,:,275:304][:,:,order]*sign+nom
    vel=obs[:,:,507:536][:,:,order]*sign/.05
    y=np.clip(nom+scale*u[:,:,order]*sign,lo,hi)
    assert (data('slot')==np.arange(n)).all()
    lag=t['delay'][::4,:,0].astype(int)
    mask,duration=cycle(data('episode_tick'),data('reason'),t['active'],lag,obs[:,:,69])
    r,j=np.where(mask)
    next_action=np.roll(obs[:,:,-29:],-1,axis=0)
    np.testing.assert_array_equal(next_action[mask],u[mask])
    start=4*r
    delta=lag[mask]
    hold=duration[mask]
    first=start+delta
    issued=hold>0
    # Current and following decisions are active at their boundaries. Avoid
    # overcounting the held span when the next episode ends mid-command.
    full=(data('reason')[r+1,j]==0)
    q,dq=t['q'],t['dq']
    qerr=abs(pos[mask]-q[start-1,j])
    verr=abs(vel[mask]-dq[start-1,j])
    assert qerr.max()<=.010001 and verr.max()<=.500003
    requested=t['requested'][first,j]
    actual=t['applied']
    predicted=kp*(y[mask]-pos[mask])-kd*vel[mask]
    exact=kp*(y[mask]-q[first-1,j])-kd*dq[first-1,j]
    np.testing.assert_allclose(requested[issued],exact[issued],atol=.00005,rtol=1.e-6)
    np.testing.assert_allclose(actual[first[issued],j[issued]],y[mask][issued],atol=5.e-7,rtol=0.)
    # Independently verify both ends of a dropped command.
    dropped=~issued
    assert (data('episode_tick')[r[dropped],j[dropped]]>=4).all()
    for sub in range(4):
        np.testing.assert_allclose(actual[start[dropped]+sub,j[dropped]],
                                   y[r[dropped]-1,j[dropped]],atol=5.e-7,rtol=0.)
    np.testing.assert_allclose(actual[first[dropped],j[dropped]],y[r[dropped]+1,j[dropped]],atol=5.e-7,rtol=0.)
    for tick in range(8):
        keep=full&(hold>tick)
        np.testing.assert_allclose(actual[first[keep]+tick,j[keep]],y[mask][keep],atol=5.e-7,rtol=0.)
    uncertainty=kp*.01+kd*.5
    assert np.all(abs(predicted[delta==0]-requested[delta==0])<=uncertainty+3e-5)
    advantage=data('advantage')[mask]
    reward=data('reward')[mask]
    def row(use):
        return dict(count=int(use.sum()),abs_advantage_sum=float(abs(advantage[use].astype(float)).sum()),
                    reward_sum=float(reward[use].astype(float).sum()),
                    reward_nonzero=int((reward[use]!=0.).sum()),advantage_nonzero=int((advantage[use]!=0.).sum()))
    groups={}
    for s,subset in [('up',j%2==0),('down',j%2==1)]:
        complete=full&subset
        groups[s]=dict(all=row(subset),dropped=row(subset&dropped),all_applied=row(subset&issued),
            full_durations=np.bincount(hold[complete],minlength=9).tolist(),
            delayed_to_next_cycle=int((subset&(delta==4)).sum()),
            by_lag=[rates(subset&issued&(delta==lag_i),requested,predicted,uncertainty,cap) for lag_i in range(5)])
    return dict(decisions=nt*n//4,eligible=len(j),max_q_error=float(qerr.max()),max_dq_error=float(verr.max()),
                max_request_error=float(np.abs(requested[issued]-exact[issued]).max()),by_direction=groups)

def summarize(segments):
    out=dict(windows=segments,decisions=sum(r['decisions'] for r in segments.values()),
             eligible=sum(r['eligible'] for r in segments.values()))
    for k in ['max_q_error','max_dq_error','max_request_error']:
        out[k]=max(r[k] for r in segments.values())
    def merge(items):
        assert items
        first=items[0]
        if isinstance(first,dict):
            return {k:merge([x[k] for x in items]) for k in first}
        if isinstance(first,list):
            return [merge(x) for x in zip(*items,strict=True)]
        return sum(items)
    for label,sides in [('up',['up']),('down',['down']),('all',['up','down'])]:
        blocks=[r['by_direction'][s] for r in segments.values() for s in sides]
        result=merge(blocks)
        for i,field in enumerate(result['by_lag']):
            field['max_error_nm']=max(r['by_lag'][i]['max_error_nm'] for r in blocks)
            assert field['actual_axis_ticks']==field['estimate']['hit']+field['estimate']['miss']
        assert result['all']['count']==result['dropped']['count']+sum(z['commands']for z in result['by_lag'])
        out[label]=result
    assert out['all']['all']['count']==out['eligible']
    return out


if __name__=='__main__':
    import sys,hashlib
    directory=Path(sys.argv[1])
    dest=Path(sys.argv[2])
    def read(p):
        return json.loads(p.read_text())
    hardware=read(Path('pilots/gpu1_physxfit_200/after1/hardware.json'))
    windows={}
    fingerprint={}
    for tag in ('fx','fy'):
        prefix=f'gpu1_ppo_346_{tag}_'
        sample=read(directory/(prefix+'sample.json'))
        assert sample['seed']==(31003 if tag=='fx' else 31004)
        assert sample['test']['feedback']=='gpu1_physxfit_200'
        for i in range(2):
            v=sample['windows'][i]
            files=[directory/f'{prefix}{word}{i}.npz' for word in ('batch','ticks')]
            for f,k in zip(files,('batch','ticks')):
                fingerprint[f.name]=v[k]
                assert hashlib.sha256(f.read_bytes()).hexdigest()==v[k]
            with np.load(files[0])as b,np.load(files[1])as t:
                windows[tag+str(i)]=analyze(dict(b),dict(t),hardware)
    result=summarize(windows)
    result['sources']=fingerprint
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
