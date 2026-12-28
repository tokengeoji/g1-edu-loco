"""Last downward support from measured foot contact forces, velocities and top-face residuals."""
from collections import Counter
from pathlib import Path
import hashlib
import tarfile
import io
import sys
import json
import numpy as np


def run_length(ok):
    idx = np.arange(1,len(ok)+1)
    return int((idx-np.maximum.accumulate(np.where(ok,0,idx))).max(initial=0))


def trial(z,detail,geom,last):
    c = z['contact_extra']
    rec = json.loads(str(z['record']))
    assert rec['hz']==200 and rec['n']==10 and last['foot'] in 'LR'
    foot = ('left' if last['foot']=='L' else 'right')
    bodies,geoms = z['body_names'].tolist(), z['geom_names'].tolist()
    foot_id = bodies.index(foot+'_ankle_roll_link')
    t = c[:,0].astype(int)
    w = rec['weight_n']
    ok = (c[:,1]==foot_id)&(c[:,3]>0)&(c[:,4]>=.95)&(t>detail['ticks'][8])
    step = ok&(c[:,2]==geoms.index('iic_tread_10'))
    landing = ok&(c[:,2]==geoms.index('iic_landing'))
    inside = (c[:,5]>=3.61-1e-8)&(c[:,5]<=3.90+1e-8)&(abs(c[:,6])<=.65+1e-8)
    top = abs(c[:,7]-.5*c[:,14]*c[:,4])<1e-6
    plateau = (abs(c[:,14]+.005)<1.e-8)&(c[:,4]>.999999)&(c[:,7]<-.002501)
    def load(mask):
        return np.bincount(t[mask],weights=c[mask,10]/w,minlength=rec['steps']+1)
    all_z,inside_z,strict,flat = [load(mask) for mask in (step,step&inside,step&inside&top,landing)]
    last_tick = detail['ticks'][9]
    ticks = np.arange(last_tick-7,last_tick+1)
    assert len(ticks)==8 and last_tick<=rec['steps']
    first = int(t[step].min())
    initial = step&(t==first)
    assert first>=5
    v = np.average(c[initial,13],weights=c[initial,3])
    root = z['root']
    joint_names = z['joint_names'].tolist()
    joint = [joint_names.index(foot+'_'+k+'_joint') for k in ('knee','ankle_pitch','ankle_roll')]
    state = z['state']
    # Offset -2 uses the state preceding integration of the first contact tick.
    q = state[first-2,joint]
    dq = state[first-2,29+np.array(joint)]
    loss = step&inside&~top&np.isin(t,ticks)
    peak = np.maximum(all_z,0)
    return dict(id=detail['id'],foot=foot,geometry=geom['geometry'],landing=geom['landing'],
                matched_start=detail['dist'],stance=detail['seq'],first_tick=first,
                down_m_s=float(-v),pelvis_down_m_s=float(-root[first-2,9]),
                pelvis_vx_m_s=float(root[first-2,7]),q=q.tolist(),dq=dq.tolist(),
                peak_bw=float(peak[ticks].max()),peak_total_bw=float((peak[ticks]+flat[ticks]).max()),
                impulse_bw_s=float(peak[ticks].sum()*.005),overlap_ticks=int((flat[ticks]>0).sum()),
                min_vertical=float(all_z[ticks].min()),min_inside=float(inside_z[ticks].min()),
                min_top=float(strict[ticks].min()),support_ms=5*run_length(strict>=.35),
                dropped_ticks=int((strict[ticks]<.35).sum()),dropped_rows=int(loss.sum()),
                at_plateau=int((loss&plateau).sum()),unexplained=int((loss&~plateau).sum()),
                missing_force_bw=float((inside_z[ticks]-strict[ticks]).max()),
                overrun_m=geom['distance'],min_up=geom['minimum_up'])


def measure(d):
    last = json.loads((d/'last_tread.json').read_text())
    raw = {r['id']:r for r in last['episodes']}
    geom = json.loads((d/'support_geometry.json').read_text())['episodes']
    details = {r['id']:r for r in map(json.loads,(d/'details.jsonl').read_text().splitlines())}
    digest = {r['id']:r['sha256'] for r in map(json.loads,(d/'trials.jsonl').read_text().splitlines())}
    rows = []
    with tarfile.open(d/'traces.tar','r|*') as tar:
        for f in tar:
            key = Path(f.name).stem
            if not f.isfile() or key not in raw:
                continue
            b = tar.extractfile(f).read()
            assert hashlib.sha256(b).hexdigest()==digest[key]
            with np.load(io.BytesIO(b)) as z:
                rows.append(trial(z,details[key],geom[key],raw.pop(key)))
    assert not raw and len(rows)==last['aggregate']['n']
    def summary(group):
        if not group:
            return dict(n=0)
        return dict(n=len(group),foot=dict(Counter(r['foot'] for r in group)),
                    full_vertical=sum(r['min_vertical']>=.35 for r in group),
                    full_inside=sum(r['min_inside']>=.35 for r in group),
                    any_top_loss=sum(r['dropped_ticks']>0 for r in group),
                    only_plateau_loss=sum(bool(r['dropped_rows']) and r['unexplained']==0 for r in group),
                    less_than_40ms=sum(r['support_ms']<40 for r in group),
                    simultaneous=sum(r['overlap_ticks']>0 for r in group),
                    median={k:float(np.median([r[k] for r in group])) for k in
                            ('support_ms','down_m_s','pelvis_down_m_s','pelvis_vx_m_s','peak_bw','peak_total_bw',
                             'impulse_bw_s','overlap_ticks','min_vertical','min_top','dropped_ticks','missing_force_bw')},
                    joint_velocity_median=np.median([r['dq'] for r in group],axis=0).tolist())
    groups = dict(confirmed=summary([r for r in rows if r['geometry'] and r['landing']]),
                  geometry=summary([r for r in rows if not r['geometry']]),
                  flat=summary([r for r in rows if not r['landing']]))
    return dict(aggregate=groups,source=last['aggregate'],episodes=rows)


if __name__=='__main__':
    result = measure(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in result['aggregate'].items():
        if v['n']:
            print(k,v['n'],v['foot'],v['full_inside'],v['only_plateau_loss'],v['less_than_40ms'],
                  [round(v['median'][f],3) for f in ('support_ms','down_m_s','pelvis_down_m_s','peak_bw','overlap_ticks')])
