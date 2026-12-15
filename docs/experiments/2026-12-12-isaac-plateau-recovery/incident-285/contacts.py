"""Read-only secondary scoring of frozen 75-lane v3 panels on their recorded 500 Hz prefixes."""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
import runpy

import numpy as np
from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL, rotation_wxyz
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_first_contact import classify_first_contact, terminal_contact_witness
from simulation.isaaclab.stair_slip import DT, SAFE_GAIT_RULE_ID, LoadedFootSlip, slip_criteria


witness = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'ppo/paired-downhill.py'))
SIDE = ('left', 'right')


def prefix_outcome(original, material_tick, recorded_ticks):
    if material_tick == recorded_ticks and original in {"foot_side_collision", "body_collision", "course_exit", "fall", "loss_of_balance", "backward_facing", "nonfoot_support"}:
        return original
    if material_tick is not None:
        return 'loaded_foot_slip'
    if original == 'loaded_foot_slip':
        return 'censored_at_legacy_slip'
    return original



def half_ulp(array):
    """Per-component final float32 round-to-nearest radius; conservative at binade boundaries."""
    value = np.asarray(array,np.float32)
    upper = np.nextafter(value,np.float32(np.inf)).astype(float) - value
    lower = value.astype(float) - np.nextafter(value,np.float32(-np.inf))
    return .5*np.maximum(upper,lower)


def position_bounds(sample, start, end, foot_id):
    """Bound only quantization of the stored inputs, not upstream errors in the simulator."""
    lane = sample['meta']
    pose = np.concatenate(([lane['initial_state']['foot_pose']],sample['physics_foot_pose']))[:,foot_id]
    vel = np.concatenate(([lane['initial_state']['foot_vel']],sample['physics_foot_vel']))[:,foot_id]
    pts = sample['contact_points']; cticks = sample['contact_accepted_tick']
    selected = (sample['contact_sensor_id']==foot_id) & (pts[:,0]>0) & (pts[:,6]>=MIN_TOP_NORMAL_Z)
    rows = []
    for tick in range(start+1,end+1):
        p = pts[selected & (cticks==tick)].astype(float)
        x,n,f = p[:,1:4],p[:,4:7],p[:,0]
        poses = pose[tick-1:tick+1]; q=poses[:,3:]; t=poses[:,:3]
        r0,r1 = witness['rot'](q).as_matrix()
        offset = x-t[1]
        local = offset @ r1
        delta = t[1]-t[0]+local@(r1-r0).T
        tangent = delta-(delta*n).sum(axis=1)[:,None]*n
        time_speed = np.linalg.norm(tangent,axis=1)/DT
        # Rotating a unit quaternion is Lipschitz with ||dR||_2 <= 2 ||dq_normalized||.
        # Normalizing the decoded and perturbed inputs gives ||dq_normalized|| <= 2 e/(||q||-e).
        eq=np.linalg.norm(half_ulp(q),axis=1)
        er0,er1=4*eq/(np.linalg.norm(q,axis=1)-eq)
        et0,et1=np.linalg.norm(half_ulp(t),axis=1)
        ec=np.linalg.norm(half_ulp(x),axis=1); en=np.linalg.norm(half_ulp(n),axis=1)
        a=np.linalg.norm(r1-r0,ord=2)
        # A=(R1-R0) R1^T; ||dA|| <= er1+er0+a*er1; exact R1' is orthogonal.
        d_a=er1+er0+a*er1
        d_delta=et0+et1+(a+d_a)*(ec+et1)+d_a*np.linalg.norm(offset,axis=1)
        # ||I-nn^T|| = 1 for unit normals. Allow component errors of the final normal.
        d_project=(2*np.linalg.norm(n,axis=1)+en)*en
        uncertainty=((1+d_project)*d_delta+d_project*np.linalg.norm(delta,axis=1)+1e-12)/DT
        ef=half_ulp(f); low=np.sum(np.maximum(f-ef,0)*np.maximum(time_speed-uncertainty,0))/sum(f+ef)
        high=np.sum((f+ef)*(time_speed+uncertainty))/sum(f-ef)
        avg_v=np.average(tangent,weights=f,axis=0)/DT
        avg_error=(np.sum((f+ef)*uncertainty) + np.sum(ef*(time_speed+np.linalg.norm(avg_v)))) / sum(f-ef)
        if np.min(n[:,2]-en) < MIN_TOP_NORMAL_Z or np.sum(f-ef) < lane['support']['support_threshold_n']:
            raise ValueError('Uncertain contact inclusion or loading in the claimed witness')
        post=vel[tick,:3]+np.cross(vel[tick,3:],offset);post-=n*np.sum(post*n,axis=1)[:,None]
        rpy=witness['rot'](q[-1]).as_euler('xyz',degrees=True)
        rows.append(dict(tick=tick,weighted_speed_m_s=float(np.average(time_speed,weights=f)),
                         lower_m_s=float(low),upper_m_s=float(high),force_n=float(sum(f)),
                         net_xy_mm=(avg_v[:2]*DT*1000).tolist(),
                         component_error_mm=float(avg_error*DT*1000),
                         post_twist_speed_m_s=float(np.average(np.linalg.norm(post,axis=1),weights=f)),
                         y_world_m=float(t[1,1]),y_f32_spacing_mm=float(half_ulp(t[1,1])*2000),
                         y_delta_pose_mm=float((t[1,1]-t[0,1])*1000),foot_roll_deg=float(rpy[0]),
                         foot_roll_rate_world_x_rad_s=float(vel[tick,3])))
    floor=slip_criteria(MATERIAL)['speed_floor_m_s']
    net=np.sum([r['net_xy_mm'] for r in rows],axis=0)
    error=sum(r['component_error_mm'] for r in rows)
    signs=[int(np.sign(r['net_xy_mm'][1])) if abs(r['net_xy_mm'][1])>r['component_error_mm'] else 0 for r in rows]
    return dict(net_xy_mm=net.tolist(), conservative_net_xy_low_mm=(net-error).tolist(),
                conservative_net_xy_high_mm=(net+error).tolist(), guaranteed_y_sign_by_tick=signs,
                min_reversals_on_adjacent_ticks=sum(a*b<0 for a,b in zip(signs,signs[1:])),
                source='Final float32 rounding intervals only; upstream simulation, solver and transform errors are unbounded here.',
                start_tick=start+1,end_tick=end,speed_floor_m_s=floor,
                ticks_whose_lower_bound_exceeds_floor=[r['tick'] for r in rows if r['lower_m_s']>floor],
                steps=rows)


def point_motion(sample, target_tick):
    """Cross-check the SciPy reconstruction against the online estimator; integrate force-weighted vectors."""
    lane = sample['meta']
    initial_feet = np.asarray(lane['initial_state']['foot_pose'])
    poses = np.concatenate(([initial_feet], sample['physics_foot_pose']))
    points = sample['contact_points']
    top = (sample['contact_sensor_id'] < 2) & (points[:, 0] > 0) & (points[:, 6] >= MIN_TOP_NORMAL_Z)
    t = sample['contact_accepted_tick'][top]
    foot = sample['contact_sensor_id'][top]
    p = points[top].astype(float)
    current, prior = poses[t,foot], poses[t-1,foot]
    r0, r1 = rotation_wxyz(prior[:,3:]), rotation_wxyz(current[:,3:])
    # The same physical sole point is evaluated at each end of its own 2 ms interval.
    local = np.einsum('ni,nij->nj', p[:,1:4]-current[:,:3], r1)
    delta = current[:,:3] - prior[:,:3] + np.einsum('ni,nji->nj',local,r1-r0)
    normals = p[:,4:7]
    v = (delta - (delta * normals).sum(axis=1)[:,None]*normals) / DT
    end = lane['accepted_ticks']
    force, weighted_speed = np.zeros((end,2)), np.zeros((end,2))
    weighted_v = np.zeros((end,2,3))
    np.add.at(force, (t-1,foot), p[:,0])
    np.add.at(weighted_speed, (t-1,foot), p[:,0]*np.linalg.norm(v,axis=1))
    np.add.at(weighted_v, (t-1,foot), p[:,0,None]*v)
    threshold = lane['support']['support_threshold_n']
    loaded = force >= threshold
    speed = np.divide(weighted_speed,force,out=np.zeros_like(force),where=loaded)
    avg = np.divide(weighted_v,force[:,:,None],out=np.zeros_like(weighted_v),where=loaded[:,:,None])
    tracker = LoadedFootSlip(MATERIAL)
    for i in range(end):
        tracker.observe(i+1,force[i],weighted_speed[i],threshold)
    w = tracker.witness
    assert (w['accepted_tick'] if w else None) == target_tick
    out = {'loaded_force_threshold_n':threshold, 'first_witness': w,
           'integrals_over_recorded_loaded_samples': {side: {
                'path_mm': float(np.sum(speed[:,f])*DT*1000),
                'net_tangent_xy_mm': (avg[:,f,:2].sum(axis=0)*DT*1000).tolist()
            } for f,side in enumerate(SIDE)}}
    if w is not None and lane['outcome']=='complete':
        f = SIDE.index(w['foot'])
        start = target_tick - w['contiguous_ticks']
        out['witness_burst'] = {'ticks':[start+1,target_tick], 'duration_s':(target_tick-start)*DT,
            'steps':[dict(tick=j+1,load_n=float(force[j,f]),speed_m_s=float(speed[j,f]),vx_m_s=float(avg[j,f,0]),
                          vy_m_s=float(avg[j,f,1])) for j in range(start,target_tick)],
            'net_tangent_xy_mm':(avg[start:target_tick,f,:2].sum(axis=0)*DT*1000).tolist(),
            'weighted_path_mm':float(speed[start:target_tick,f].sum()*DT*1000)}
        out["float32_bounds"] = position_bounds(sample,start,target_tick,f)
    return out


def audit(panel_path):
    if not __debug__:
        raise ValueError("Raw replay requires enabled provenance assertions")
    panel_path = panel_path.resolve()
    panel = json.loads(panel_path.read_bytes())
    prov = panel['raw'].copy()
    source = (panel_path.parents[2]/'partial-traces'/prov['receipt_path']).resolve(strict=True)
    prov['receipt'] = str(source)
    assert source.is_relative_to((panel_path.parents[2]/'partial-traces/all-rollouts').resolve())
    assert source.parent.name == prov['receipt_sha256']
    receipt, records = witness['load_selected'](prov, range(75))
    assert receipt['gait_rule_id'] == SAFE_GAIT_RULE_ID and receipt['archive_kind'] == 'all_started_episodes'
    assert receipt['status'] == 'recorded' and receipt['seed'] == panel['command_experiment']['seed']
    assert receipt['policy_mode'] == 'student_mean' and receipt['physics_dt_s'] == DT
    assert receipt['behavior_policy_sha256'] == prov['behavior_policy_sha256']
    assert receipt['run_id'] == prov['run_id'] and panel['command_experiment']['mode']=='random-speed-entry-v3'
    assert witness['sha'](Path(receipt['checkpoint_path'])) == prov['checkpoint_sha256'] == panel['checkpoint_sha256']
    assert len({(r['course'],r['rise_m'],r['going_m']) for r in receipt['lanes']}) == 75
    assert sorted(c['slot'] for c in panel['cells']) == list(range(75))
    results = []
    for cell in panel['cells']:
        slot = cell['slot']
        sample = records[slot]
        lane = sample['meta']
        tick = lane['accepted_ticks']
        support = lane['support']
        assert all(lane[k] == cell[k] for k in ('slot','course','going_m','rise_m','outcome'))
        assert lane['course_geometry']['loaded_slip_criteria'] == slip_criteria(LEGACY)
        assert np.array_equal(sample['physics_accepted_tick'], np.arange(1,tick+1))
        args = (receipt['surface_names'],receipt['terrain_sensor_links'],sample['contact_accepted_tick'],
                sample['contact_sensor_id'],sample['contact_surface_id'],sample['contact_points'])
        first = classify_first_contact(lane,*args)
        for key in ('first_stair_contact_tick','first_stair_contact_observed','collision_on_first_stair_contact'):
            assert first[key] == cell[key]
        slip = witness['loaded_witness'](sample,receipt,tick)
        m = slip[MATERIAL]
        event = m['first_violation']
        target_tick = event['accepted_tick'] if event else None
        vectors = point_motion(sample,target_tick)
        collision = support['forbidden_contact']
        if collision:
            assert terminal_contact_witness(collision,*args).any()
            collision = dict(collision,horizontal_normal_force_n=collision['normal_n']*math.hypot(*collision['normal_w'][:2]))
        results.append(dict(slot=slot,course=lane['course'],rise_m=lane['rise_m'],going_m=lane['going_m'],outcome=lane['outcome'],
            recorded_ticks=tick,first_contact_tick=first['first_stair_contact_tick'],collision_on_first_contact=bool(first['collision_on_first_stair_contact']),
            stable_first=cell['first_stable'],ascent_levels=support['ascent_levels'],descent_levels=support['descent_levels'],stopped_s=support['stopped_s'],
            bilateral_s=support['bilateral_stop_contact_s'],slip_old=slip[LEGACY]['first_violation'],slip_material=event,
            material_max_path_mm=m['max_burst_mm'],material_max_duration_ms=m['max_duration_ms'],material_max_window_mm=m['max_window_mm'],
            prefix_outcome=prefix_outcome(lane['outcome'],target_tick,tick),motion=vectors,contact=collision))
    courses = {}
    for name in ('all','up','down','continuous'):
        group = [r for r in results if name=='all' or r['course']==name]
        courses[name] = dict(trials=len(group),reached=sum(r['first_contact_tick'] is not None for r in group),
            first_collisions=sum(r['collision_on_first_contact'] for r in group),stable_first=sum(r['stable_first'] for r in group),
            recorded_outcomes=Counter(r['outcome'] for r in group),material_prefix_outcomes=Counter(r['prefix_outcome'] for r in group),
            collision_surfaces=Counter(r['contact']['surface'] for r in group if r['contact']))
    assert courses['all']['recorded_outcomes']==panel['terminal_causes']
    return dict(schema='material-slip-prefix-audit-v1',source=str(panel_path),source_sha256=witness['sha'](panel_path),update=panel['ppo_updates'],raw=prov,seed=receipt['seed'],
        gait_rule=receipt['gait_rule_id'],material_criteria=slip_criteria(MATERIAL),courses=courses,
        slips_on_identical_prefixes=Counter(f"prior={int(r['slip_old'] is not None)},material={int(r['slip_material'] is not None)}" for r in results), rows=results)


def compact_index(paths):
    index = []
    for p in paths:
        d = json.loads(p.read_bytes())
        assert d['schema']=='material-slip-prefix-audit-v1' and len(d['rows'])==75
        index.append(dict(update=d['update'],raw_audit=str(p.resolve()),raw_audit_sha256=witness['sha'](p),original_score=d['source'],
            original_score_sha256=d['source_sha256'],original_receipt_sha256=d['raw']['receipt_sha256'],
            original_dataset_sha256=d['raw']['dataset_sha256'],checkpoint_sha256=d['raw']['checkpoint_sha256'],courses=d['courses'],
            confusion_on_identical_prefixes=d['slips_on_identical_prefixes'],
            originally_complete=[dict(slot=r['slot'],course=r['course'],rise_m=r['rise_m'],going_m=r['going_m'],
                 strict_material_prefix_outcome=r['prefix_outcome'],material_witness=r['slip_material'])
                 for r in d['rows'] if r['outcome']=='complete']))
    return dict(schema='material-slip-prefix-index-v1',panels=sorted(index,key=lambda r:r['update']))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path,nargs='+',help='Original panel, or completed sidecars with --index')
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--index',action='store_true')
    args = cli.parse_args()
    if args.output.resolve() in [p.resolve() for p in args.source]:
        cli.error('Choose a separate file for the secondary score')
    if args.index:
        evidence = compact_index(args.source)
    else:
        if len(args.source)!=1:
            cli.error('Use one original panel per run')
        evidence = audit(args.source[0])
        if args.output.resolve().is_relative_to(args.source[0].resolve().parents[2]):
            cli.error('Write the secondary score outside the original training directory')
    args.output.write_text(json.dumps(evidence,allow_nan=False,indent=2)+'\n')
