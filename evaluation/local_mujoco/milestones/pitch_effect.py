"""Relate the first target change to applied torques and foot load in matched trials."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile

import numpy as np

from cap_report import compare
from verify_ticks import require


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def keys(d):
    rows = {}
    for v in map(json.loads,(d/'trials.jsonl').read_text().splitlines()):
        key = v['di'],v['index'],v['seed'],v['dist'],v['initial_y_m']
        require(key not in rows and v['hz']==200 and v['speed']==.5, 'start')
        rows[key] = v
    require(len(rows)==200, 'panel')
    return rows


def archive_index(f):
    files = [m for m in f if m.name.endswith('.npz')]
    d = {Path(m.name).stem:m for m in files}
    require(len(files)==len(d)==200,'trajectory files')
    return d


def read(f,index,episode):
    buf = f.extractfile(index[episode['id']]).read()
    require(hashlib.sha256(buf).hexdigest()==episode['sha256'],'rollout digest')
    with np.load(io.BytesIO(buf),allow_pickle=False) as z:
        require(z['joint_names'][26]=='right_ankle_pitch_joint','axis')
        q, dq, tau = np.split(z['state'],3,axis=1)
        c = z['contact_extra']
        mask = (c[:,1]==z['body_names'].tolist().index('right_ankle_roll_link')) & (c[:,3]>0)
        weight = episode['weight_n']
        load = np.bincount(c[mask,0].astype(int),weights=c[mask,10]/weight,minlength=len(q)+1)[1:]
        bounds = z['bounds']
        target = z['control'][:,7:36]
        actual = np.clip(target,bounds[2],bounds[3])
        bad = np.flatnonzero((q[:,26]<bounds[2,26]) | (q[:,26]>bounds[3,26]))
        require(bool(len(bad))==('right_ankle_pitch_joint' in episode['joints']), 'ankle breach')
        return dict(target=actual, raw=target, action=z['control'][:,36:], q=q, dq=dq, tau=tau, limit=bounds[5,26], load=load,
                    hit=int(bad[0]) if len(bad) else None, bounds=bounds)


def impact(a,b):
    ca,cb = a['raw'],b['raw']
    n = min(len(ca),len(cb))
    different = np.flatnonzero((ca[:n]!=cb[:n]).any(1))
    before = a['hit']
    out = dict(control_change=bool(len(different)), breach_before=before is not None,
               breach_after=b['hit'] is not None, guard_limit_nm=float(a['limit']))
    np.testing.assert_array_equal(a['bounds'],b['bounds'])
    i = int(different[0]) if len(different) else n
    t = 4*i
    if not len(different):
        require(len(ca)==len(cb),'divergent count')
    applied_diff = np.flatnonzero((a['target'][:n]!=b['target'][:n]).any(1))
    if len(different):
        require(np.array_equal(a['action'][:i],b['action'][:i]) and
                np.flatnonzero(a['action'][i]!=b['action'][i]).tolist()==[26], 'first action')
        require(len(applied_diff)>0 and applied_diff[0]>=i, 'first applied change')
        t = 4*int(applied_diff[0])
        out.update(same_first_command=bool(t>4*i), applied_lag_ms=(t-4*i)*5)
        if t>4*i:
            out['axes_at_delayed_change'] = int(np.count_nonzero(a['target'][t//4]!=b['target'][t//4]))
    for k in ('q','dq','tau','load'):
        np.testing.assert_array_equal(a[k][:t],b[k][:t])
    if not len(different):
        return out
    require(np.flatnonzero(ca[i]!=cb[i]).tolist()==[26], 'other joint changed first')
    t = 4*i
    j = min(t+4,len(a['tau']),len(b['tau']))
    require(j>t,'missing state')
    out.update(
        first_raw_target_delta=abs(float(ca[i,26]-cb[i,26])),
        first_target_delta=abs(float(a['target'][i,26]-b['target'][i,26])),
        first_torque_delta=abs(float(a['tau'][t,26]-b['tau'][t,26])),
        peak_torque_delta=float(np.max(abs(a['tau'][t:j,26]-b['tau'][t:j,26]))),
        first_load_delta=abs(float(a['load'][t]-b['load'][t])),
        peak_load_delta=float(np.max(abs(a['load'][t:j]-b['load'][t:j]))),
        initial_both_saturated=bool(min(abs(a['tau'][t,26]),abs(b['tau'][t,26]))>=a['limit']-1.e-5),
        first_window_torque_same=bool((a['tau'][t:j,26]==b['tau'][t:j,26]).all()))
    if before is not None:
        out['lead_ticks'] = before+1-t
    return out


def describe(events):
    result = {'n':len(events)}
    for k in sorted({k for r in events for k in r}):
        nums = [v[k] for v in events if k in v]
        if isinstance(nums[0],bool):
            result[k] = sum(nums)
        else:
            result[k] = dict(n=len(nums), minimum=min(nums), median=float(np.median(nums)), maximum=max(nums))
    result['removed'] = sum(r['breach_before'] and not r['breach_after'] for r in events)
    result['introduced'] = sum(r['breach_after'] and not r['breach_before'] for r in events)
    return result


def audit(base,study):
    for f in ('exported/actor.onnx','exported/0-depth_encoder.onnx'):
        require(digest(base/base.name/f)==digest(study/study.name/f),'policy graph')
    for f in ('raw_eval.py','residual.py','matrix_50.json'):
        require(digest(base/'source'/f)==digest(study/'source'/f),'same simulator')
    old,new = [json.loads((d/d.name/'residual.json').read_text()) for d in (base,study)]
    require(new['source_policy_sha256']==digest(base/base.name/'residual.json'), 'parent')
    require(all(new[k]==v for k,v in old.items() if k!='protect_sha256'), 'precursor recipe')
    a,b = keys(base),keys(study)
    require(a.keys()==b.keys(),'paired trials')
    report = dict(base=base.name,candidate=study.name,lead_s=new['right_pitch_lead_s'], transitions=compare(base,study))
    by_side = {'UP':[], 'DOWN':[]}
    with ExitStack() as stack:
        files = [stack.enter_context(tarfile.open(d/'traces.tar')) for d in (base,study)]
        tar = [archive_index(f) for f in files]
        for k in a:
            by_side[k[0]].append(impact(read(files[0],tar[0],a[k]),read(files[1],tar[1],b[k])))
    for side,rows in by_side.items():
        report[side] = dict(all=describe(rows),previous_pitch_breach=describe([v for v in rows if v['breach_before']]))
    return report


if __name__=='__main__':
    baseline, candidate, out = map(Path,sys.argv[1:])
    result=audit(baseline,candidate)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('changed',*[result[side]['all']['control_change'] for side in ('UP','DOWN')])
    print(result['DOWN']['previous_pitch_breach'])
