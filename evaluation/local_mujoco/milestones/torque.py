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
