"""Check applied torques against delayed joint targets at every reconstructible tick."""
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
from verify_ticks import require


def replay(d):
    hw=json.loads((d/f'after{d.name[3]}/hardware.json').read_text())
    worst=0.
    ticks=0
    with tarfile.open(d/'traces.tar','r|*') as tar:
        for member in tar:
            if not member.name.endswith('.npz'):
                continue
            with np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False) as z:
                r=json.loads(str(z['record']))
                order=np.argsort(hw['actor_indices'])
                kp,kd=[np.array(hw[k])[order] for k in ('kp_nm_per_rad','kd_nm_per_rad_s')]
                q,dq,tau=np.split(z['state'],3,axis=1)
                lo,hi,_,cap=z['bounds'][2:]
                targets=np.clip(z['control'][:,7:36],lo,hi)
                if 'issued_targets' in z:
                    require(d.name.endswith('_reserve') and r['hz']==200 and 'control_delay_ticks' not in r,
                            'PD test conditions')
                    first=z['initial_pd']
                    x=np.vstack([first[0],q[3::4]])[:len(targets)]
                    v=np.vstack([first[1],dq[3::4]])[:len(targets)]
                    # Recompute by clamping torque, not by repeating the interval implementation.
                    limit=cap-(kd*.5+kp*.01)
                    demand=kp*(targets-x)-kd*v
                    clipped=np.clip(demand,-limit,limit)
                    projected=targets+(clipped-demand)/kp
                    issued=z['issued_targets']
                    np.testing.assert_allclose(issued,np.clip(projected,lo,hi),rtol=0,atol=2.e-6)
                    require(int((abs(kp*(issued-x)-kd*v)>limit+2.e-5).sum())==r['infeasible_axes'],
                            'infeasible command count')
                    targets=issued
                    np.testing.assert_allclose(tau[0],np.clip(kp*(issued[0]-first[0])-kd*first[1],-cap,cap),
                                               rtol=0,atol=2.e-5)
                    ticks+=1
                rate_test=r.get('target_limiter')=='position-and-slew'
                require(rate_test==d.name.endswith('_slew')==('rate_targets' in z),'rate test identifier')
                if rate_test:
                    recorded=z['rate_targets']
                    require(recorded.shape==(len(targets)+1,len(lo)),'initial target and all commands')
                    delta=z['bounds'][4]*.02
                    command=np.clip(z['control'][:,7:36],recorded[:-1]-delta,recorded[:-1]+delta)
                    targets=np.clip(command,lo,hi)
                    require(np.array_equal(targets,recorded[1:]),'slew recurrence')
                lag=np.asarray(r.get('control_delay_ticks',[0]*len(targets)))
                factor=r['hz']//50
                require(lag.shape==(len(targets),) and ((lag>=0)&(lag<=factor)).all(),'delays')
                tick=np.arange(1,len(q))
                k=tick//factor
                selected=k-(tick%factor<lag[k])
                # Initial state was not saved before the first command.
                tick=tick[selected>=0]
                command=targets[selected[selected>=0]]
                expected=np.clip(kp*(command-q[tick-1])-kd*dq[tick-1],-cap,cap)
                err=float(np.max(abs(expected-tau[tick]),initial=0.))
                worst=max(worst,err)
                ticks+=len(tick)
    print(d,ticks,worst,flush=True)
    require(worst<2.e-5,'PD reconstruction')


if __name__=='__main__':
    for name in sys.argv[1:]:
        replay(Path(name))
