"""Audit a 29-axis command bound with noisy recorded observations and independently logged PD demand."""
import argparse
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from issue_bound import constrain


def compact_tick(tag,i,ticks,location,digest):
    """Reduce a verified sample to observations and command application instants."""
    location.mkdir(exist_ok=True)
    ix=np.arange(5880)
    ix=ix[(ix//14)%5==ix%14%5]
    frame,slot=ix//14,ix%14
    t=4*frame
    lag=ticks['delay'][t,slot,0].astype(int)
    issue=t+lag
    start=np.minimum(issue,1679)
    active=ticks['active']
    assert active[t,slot].all()
    # If the next goal has no latency, it can displace the current one.
    real=(issue<=1679)&active[start,slot]&((lag<4)|(ticks['delay'][start,slot,0]>0))
    q,dq=ticks['q'],ticks['dq']
    path=location/f'{tag}{i}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,ix=ix,lag=lag,source=digest,applied=real,
                        current=q[t-1,slot],speed=dq[t-1,slot],
                        at_issue=q[start-1,slot],speed_at_issue=dq[start-1,slot],
                        proposed=ticks['applied'][start,slot],requested=ticks['requested'][start,slot])
    return path


def segment(p,ref,hw,sample,i):
    with np.load(p)as z,np.load(ref)as data:
        assert str(z['source'])==sample['windows'][i]['ticks']
        assert str(data['source_sha'])==sample['windows'][i]['batch']
        take=z['ix']
        np.testing.assert_array_equal(data['slot'],take%14)
        with np.load(Path('audit/credit_reference')/p.name)as full:
            assert str(full['batch'])==str(data['source_sha'])
            np.testing.assert_array_equal(full['episode_tick'][take],data['episode_tick'])
            continuing=~full['terminal'][take]
        a=data['body']
        ok=continuing&(take//14>0)&(take//14<419)&(data['episode_tick']>0)&(a[:,69]>0)&z['applied']
        q,dq,u=a[:,275:304],a[:,507:536]/.05,data['raw_action']
        names=hw['order_physx']
        def arr(k):
            return np.array(hw[k],float)
        order=np.array(hw['actor_indices'])
        sign=arr('actor_to_physx_sign')
        initial=arr('q_default_rad')
        scale=arr('action_scale_rad')
        low,high,effort=map(arr,['position_lower_rad','position_upper_rad','max_motor_torque_nm'])
        kp,kd=map(arr,['kp_nm_per_rad','kd_nm_per_rad_s'])
        observed=initial+q[:,order]*sign
        speed=dq[:,order]*sign
        base=np.clip(initial+scale*u[:,order]*sign,low,high)
        assert len(names)==29
        np.testing.assert_allclose(base[ok],z['proposed'][ok],atol=4.e-7,rtol=0)
        epos=float(abs(observed[ok]-z['current'][ok]).max())
        evel=float(abs(speed[ok]-z['speed'][ok]).max())
        assert epos<=.01001 and evel<=.50001
        issued,bad=constrain(base,observed,speed,low,high,kp,kd,effort)
        def predict(goal):
            return kp*(goal-z['at_issue'])-kd*z['speed_at_issue']
        requested=predict(base)
        np.testing.assert_allclose(requested[ok],z['requested'][ok],rtol=0.,atol=1.e-4)
        return dict(q_error=epos,dq_error=evel,lag=z['lag'][ok],lane=data['slot'][ok],
                    empty=bad[ok],raw=(abs(requested)>effort)[ok],bounded=(abs(predict(issued))>effort)[ok],
                    changed=(abs(issued-base)>1.e-9)[ok])

def reduce_rows(group):
    keys=['lag','lane','empty','raw','bounded','changed']
    a={k:np.concatenate([x[k]for x in group])for k in keys}
    def select(mask):
        orig=a['raw'][mask]
        y=a['bounded'][mask]
        return dict(decisions=int(mask.sum()),proposed_axes=int(orig.sum()),issued_axes=int(y.sum()),
                    affected=int(a['changed'][mask].sum()),infeasible=int(a['empty'][mask].sum()),
                    introduced=int((~orig&y).sum()),removed=int((orig&~y).sum()))
    stats={s:select(a['lane']%2==j)for j,s in enumerate(('up','down'))}
    stats['delay']=[select(a['lag']==j)for j in range(5)]
    stats.update({k:max(r[k]for r in group)for k in ['q_error','dq_error']})
    assert stats['delay'][0]['issued_axes']==stats['delay'][0]['infeasible']==0
    return stats


def main(cache,source,extract):
    hw=json.loads(Path('pilots/gpu1_physxfit_200/after1/hardware.json').read_bytes())
    output={'sources':{}}
    for tag in ('fx','fy'):
        prefix=f'gpu1_ppo_346_{tag}_'
        sample=json.loads((source/(prefix+'sample.json')).read_bytes())
        group=[]
        for i,row in enumerate(sample['windows']):
            tick=source/(prefix+f'ticks{i}.npz')
            ref=Path('audit/f200b_reference')/(prefix+f'batch{i}.npz')
            output['sources'].update({tick.name:row['ticks'],ref.name:row['batch']})
            if extract:
                assert hashlib.sha256(tick.read_bytes()).hexdigest()==row['ticks']
                with np.load(tick)as z:
                    compact_tick(tag,i,z,cache,row['ticks'])
            group.append(segment(cache/f'{tag}{i}.npz',ref,hw,sample,i))
        output[tag]=reduce_rows(group)
        print(tag,output[tag]['up'],output[tag]['down'])
        print([(c['decisions'],c['proposed_axes'],c['issued_axes'])for c in output[tag]['delay']])
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,default=Path('upload'))
    parser.add_argument('--extract',action='store_true')
    args=parser.parse_args()
    values=main(Path('audit/issue_reference'),args.source,args.extract)
    args.output.write_text(json.dumps(values,allow_nan=False,indent=2)+'\n')
