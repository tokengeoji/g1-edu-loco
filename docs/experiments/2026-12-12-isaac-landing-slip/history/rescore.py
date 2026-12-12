# Author: Codex (IIC)
"""Recompute archived terrain-contact velocities against the 0.05m ascent, 0.26m tread case."""
import json
from collections import Counter
from hashlib import file_digest,sha256
from pathlib import Path
import re
import argparse

import numpy as np
from scipy.spatial.transform import Rotation
from simulation.isaaclab.stair_slip import LoadedFootSlip, DT
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z

def digest(f):
    with f.open('rb') as stream: return file_digest(stream,'sha256').hexdigest()

def semantic(value):
    return sha256(json.dumps(value,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()

def binary(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def rot(q):
    return Rotation.from_quat(q[:,[1,2,3,0]])

def score(path,lane,src,number):
    m=json.loads(path.read_text());i=lane['slot'];f=path.parent/m['dataset']['path'];assert digest(f)==src['dataset_sha256']
    assert digest(Path(m['checkpoint_path']))==src['checkpoint_sha256']
    # Full load from immutable full-cohort archive; keep native vector layout for post-run reproduction.
    with np.load(f,allow_pickle=False) as arc:
        p=arc['physics_slot']==i;ac=arc['action_slot']==i; cc=arc['contact_slot']==i;ls=arc['action_slot'];at=arc['action_episode_tick']
        ticks=arc['physics_accepted_tick'][p]
        pose=np.concatenate([np.asarray(lane['initial_state']['foot_pose'])[None],arc['physics_foot_pose'][p]]).astype(float)
        vel=np.concatenate([np.asarray(lane['initial_state']['foot_vel'])[None],arc['physics_foot_vel'][p]]).astype(float)
        tracker=arc['physics_foot_surface_load'][p,:,:,1:].sum(2)
        ct,foot,surface,c=arc['contact_accepted_tick'][cc],arc['contact_sensor_id'][cc],arc['contact_surface_id'][cc],arc['contact_points'][cc]
        raw=arc['action_raw_action'][ac];cmd=arc['action_command'][ac];a=at[ac]
        body=arc['action_body_history'][ac][0]; depth=arc['action_depth_history_sha256'][ac][0]
        request=arc['action_requested_command'][ac] if 'action_requested_command' in arc else cmd
    assert np.array_equal(ticks,np.arange(1,lane['accepted_ticks']+1))
    ok=(foot<2)&(c[:,0]>0)&(c[:,6]>=MIN_TOP_NORMAL_Z);ct,foot,surface,c=ct[ok],foot[ok],surface[ok],c[ok]
    xyz,n,force=c[:,1:4],c[:,4:7],c[:,0]
    prev,cur=pose[ct-1,foot],pose[ct,foot]; vpre,vpost=vel[ct-1,foot],vel[ct,foot]
    # The runtime PhysX arrays and lever-arm arithmetic are float32; weighted force sums are float64.
    pre=vpre[:,:3].astype('f4')+np.cross(vpre[:,3:].astype('f4'),xyz-prev[:,:3].astype('f4'))
    post=vpost[:,:3].astype('f4')+np.cross(vpost[:,3:].astype('f4'),xyz-cur[:,:3].astype('f4'))
    local=rot(cur[:,3:]).inv().apply(xyz-cur[:,:3])
    finite=(xyz-(prev[:,:3]+rot(prev[:,3:]).apply(local)))/DT
    rr,ff=ct-1,foot
    F=np.zeros((len(ticks),2));np.add.at(F,(rr,ff),force)
    np.testing.assert_allclose(F,tracker[:,:,0],rtol=1e-7,atol=1e-5)
    sig={}; speeds={}; vectors={}
    th=lane['support']['support_threshold_n']
    for key, vv in [('old',pre),('post',post),('displacement',finite)]:
        tang=vv-(vv*n).sum(1)[:,None]*n
        weighted=np.zeros_like(F);np.add.at(weighted,(rr,ff),force.astype('f8')*np.linalg.norm(tang,axis=1).astype('f8'))
        vect=np.zeros((*F.shape,3));np.add.at(vect,(rr,ff),force[:,None]*tang)
        if key=='old': np.testing.assert_allclose(weighted,tracker[:,:,1],rtol=1e-6,atol=1e-5)
        speeds[key]=np.divide(weighted,F,where=F>0,out=np.zeros_like(F))
        vectors[key]=np.divide(vect,F[:,:,None],where=F[:,:,None]>0,out=np.zeros_like(vect))
        detector=LoadedFootSlip()
        for j in range(len(ticks)):detector.observe(j+1,F[j],weighted[j],th)
        sig[key]=detector.witness
    orig=lane['support']['slip_violation'];assert sig['old']['accepted_tick']==orig['accepted_tick']
    assert sig['old']['foot']==orig['foot'] and abs(sig['old']['contiguous_path_m']-orig['contiguous_path_m'])<1e-8
    side=('left','right').index(orig['foot']);stop=orig['accepted_tick']; start=stop-orig['contiguous_ticks']; lo=start
    while lo>0 and F[lo-1,side]>=th: lo-=1
    # Freeze first above-threshold contact's material point(s) in the foot frame, then follow those same
    # points before touchdown; before support they are kinematic speeds, not a slip measurement.
    ids=(ct==lo+1)&(foot==side);wd=force[ids]/force[ids].sum(); pos_local=local[ids]; normal=n[ids]
    def arrival(j):
        localw=rot(pose[j,side,3:][None]).apply(pos_local)
        vv=vel[j,side,:3]+np.cross(vel[j,side,3:],localw)
        tv=vv-np.sum(vv*normal,axis=1)[:,None]*normal
        return dict(speed=float(np.dot(wd,np.linalg.norm(tv,axis=1))),velocity_xyz=(wd@tv).tolist())
    capture=range(max(0,lo-10),stop)
    timeline=[]
    for j in capture:
        a_idx=np.searchsorted(a,j,side='right')-1
        timeline.append(dict(tick=int(j+1),load_n=float(F[j,side]),other_n=float(F[j,1-side]),material_point=arrival(j+1),
             pre_load_action=cmd[a_idx].tolist(), external=request[a_idx].tolist(),
             weighted_contact_speeds_m_s={k:float(v[j,side]) for k,v in speeds.items()},
             weighted_contact_post_velocity=vectors['post'][j,side].tolist(),
             surfaces={m['surface_names'][s]:float(force[(ct==j+1)&(foot==side)&(surface==s)].sum()) for s in np.unique(surface[(ct==j+1)&(foot==side)])}))
    win={k:float(v[start:stop,side].sum()*DT*1000) for k,v in speeds.items()}
    cp=Path(m['checkpoint_path'])
    return dict(analysis_version=2,rollout=number,original_update=number-1,slot=i,original_mode=m['policy_mode'],checkpoint_path=str(cp),
        checkpoint_sha256=src['checkpoint_sha256'],behavior_policy_sha256=src['behavior_policy_sha256'],
        original_seed=m['seed'],original_run_id=m['run_id'],geometry=lane['course_geometry']['geometry'],
        scene_reset_spec=m['reset_metadata']['profile'],reset_offset=m['reset_metadata']['reset_deltas'][i] if m['reset_metadata'].get('reset_deltas') else None,
        initial_body_history_sha256=binary(body),initial_depth_history_sha256=np.asarray(depth,dtype='u1').tobytes().hex(),
        initial_lane_state_sha256=semantic(lane['initial_state']),initial_physical_rows=lane['initial_state'],
        command_spec=lane['course_geometry'].get('command_experiment'),actor_command_sequence_sha256=binary(cmd),operator_sequence_sha256=binary(request),
        original_action_bytes_sha256=binary(raw),actions=len(a),cohort_width=len(m['lanes']), first_action=raw[0].tolist(),
        receipt=str(path),receipt_sha256=src['receipt_sha256'],dataset_sha256=src['dataset_sha256'],
        archived_support_levels=lane['support']['ascent_levels'],finish_hold_s=lane['support']['bilateral_stop_contact_s'],
        accepted_ticks=len(ticks),foot=orig['foot'],first_loaded_tick=lo+1,threshold_n=th,
        burst_from_tick=start+1,burst_ticks=orig['contiguous_ticks'],burst_window_distance_mm=win,
        full_prefix_violations=sig,old_window_path_over_9mm={k:v>9+1e-9 for k,v in win.items()},timeline=timeline,
        touchdown_pre_ms={str(t):arrival(max(0,lo+1-int(t/2))) for t in (2,10,20,40)},
        category='both' if sig['post'] is not None and sig['displacement'] is not None else 'neither' if sig['post'] is None and sig['displacement'] is None else 'post_only' if sig['post'] is not None else 'displacement_only')

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, default=Path('/workspace/runs/isaac-g1-official-stair-ft-v1'))
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    r=args.run
    t=r/'training/partial-traces'
    dest=args.output or r/'slip-contact-study'
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'cases').mkdir(exist_ok=True);idx=[json.loads(line) for line in (t/'all-rollouts/index.jsonl').read_text().splitlines()]
    rows=[]; matches={}; inventory=[]
    for e in idx:
        mat=re.fullmatch(re.escape(r.name)+r'/rollout-(\d+)-primary',e['run_id'])
        if not mat or int(mat[1])>265 or e['policy_mode']!='ppo_sample' or e['status']!='recorded': continue
        j=int(mat[1]); p=t/e['receipt_path'];assert j not in matches;matches[j]=p
        assert digest(p)==e['receipt_sha256'];m=json.loads(p.read_text());assert m['seed']==31001
        lane,=[l for l in m['lanes'] if l['course']=='up' and l['rise_m']==.05 and l['going_m']==.26]
        inventory.append(dict(rollout=j,outcome=lane['outcome'],ascent_levels=lane['support']['ascent_levels'],receipt_sha256=e['receipt_sha256'],checkpoint_sha256=e['checkpoint_sha256'],receipt=str(p)))
        if lane['outcome']=='loaded_foot_slip': rows.append((j,p,lane,e))
    assert set(matches)==set(range(1,266)) and len(rows)==94
    (dest/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    for j,p,lane,e in sorted(rows,reverse=True):
        to=dest/'cases'/f'{j:04d}.json'
        if to.exists() and json.loads(to.read_text()).get('analysis_version')==2:continue
        case=score(p,lane,e,j)
        tmp=to.with_suffix('.tmp');tmp.write_text(json.dumps(case,indent=2,allow_nan=False)+'\n');tmp.replace(to)
        if j==265 or j%9==0:print(j,case['burst_window_distance_mm'],case['category'],flush=True)
    results=[json.loads(p.read_text()) for p in sorted((dest/'cases').glob('*.json'))]
    assert len(results)==94
    for d in results:
        for bulky in ['timeline','initial_physical_rows','first_action','geometry']:d.pop(bulky)
    (dest/'cases-index.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(Counter(r['category'] for r in results),flush=True)

if __name__=='__main__':main()
