# Author: Codex (IIC)
"""Restore an archived 5 cm ascent's course guard and sensor supervisor at a physics tick."""
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_contact_motion import ContactMotion, LEGACY, RULE_IDS
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_course import Contact, CourseTracker
from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_random_command import EpisodeCommands, ORDINAL_ENTRY
from simulation.isaaclab.stair_slip import DT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def restore_commands(env, lane, a, ticks, frames, torso, feet, end):
    spec = lane['course_geometry'].get('command_experiment')
    if spec is None:
        return None, dict(mode='fixed', cameras_replayed=0, compared_commands=len(ticks), peak_command_error=0.)
    source = EpisodeCommands(1, env.cfg['scene']['camera'], spec)
    source.schedule.targets[0] = lane['course_geometry']['speed_targets_m_s']
    gate = source.gate
    exposures, axial = frames
    require(np.all(np.diff(exposures) > 0), 'Duplicate camera exposure in one lane')
    cursor, largest, decisions = 0, 0., 0
    # Replay every exposure, including those after the last policy call and before the branch tick.
    gate.active_indices = np.asarray([0], dtype=int)
    for i,tick in enumerate([*ticks, end+1]):
        while cursor < len(exposures) and exposures[cursor] <= min(tick,end):
            t = int(exposures[cursor])
            inputs = (t, axial[cursor:cursor+1], torso[t:t+1,3:])
            if spec['mode'] == ORDINAL_ENTRY:
                gate.capture(*inputs, relative_feet(torso[t],feet[t])[None])
            else:
                gate.capture(*inputs)
            cursor += 1
        if tick > end:
            break
        requested = source.schedule.requested(tick)
        require(np.array_equal(requested[0], a['requested_command'][i]), 'Archived requested command differs')
        relative = relative_feet(torso[tick],feet[tick])[None]
        result = gate.command(tick, requested.copy(), a['observed_gravity'][i:i+1], a['observed_angular'][i:i+1], relative)
        difference = float(abs(result[0]-a['command'][i]).max())
        if difference > 1e-5:
            raise ValueError(f'Sensor command differs at tick {tick}: {difference}')
        phase = gate.last[0]['phase']
        require(phase == a['entry_phase'][i].decode() and gate.last[0]['reason'] == a['entry_reason'][i].decode(),
                f'Gate state differs at tick {tick}')
        source.counts[0][phase] = source.counts[0].get(phase,0)+1
        source.tick = int(tick)
        source.nominal = requested
        source.value = torch.as_tensor(a['command'][i:i+1].copy(), dtype=torch.float32, device=env.device)
        decisions += 1
        largest = max(largest,difference)
    return source, dict(mode=spec['mode'], cameras_replayed=cursor, compared_commands=decisions,
                        peak_command_error=largest, last_cache_tick=source.tick, phase=gate.phase[0],
                        end_exposure=int(exposures[cursor-1]) if cursor else None)


def restore_prefix(env, source_receipt: Path, *, slot=15, through_tick: int):
    """Reconstruct tracking state through an accepted tick in an otherwise reset one-lane env.

    This preserves the archived *applied* command for course-guard decisions. The independently
    replayed depth/proprioceptive supervisor also verifies every delivered command, phase and reason.
    The caller separately restores articulation, actor history, camera ring and physics clock.
    """
    path = Path(source_receipt)
    m = json.loads(path.read_text())
    require(file_sha256(path) == path.parent.name, 'Unsealed source receipt')
    p = path.parent / m['dataset']['path']
    require(file_sha256(p) == m['dataset']['sha256'], 'Archive checksum differs')
    lane = m['lanes'][slot]
    require((lane['slot'],lane['course'],lane['rise_m'],lane['going_m'],lane['outcome']) ==
            (slot,'up',.05,.26,'loaded_foot_slip') and len(env.trackers) == 1, 'Unexpected replay case')
    require(0 <= through_tick <= lane['accepted_ticks'], 'Invalid cutoff')
    tracker = env.trackers[0]
    require(type(tracker) is CourseTracker and tracker.tick==0 and tracker.slip is not None,
            'Expected a fresh ascent CourseTracker with the active slip detector')
    require(tracker.course.kind == 'up' and tracker.course.truth == lane['course_geometry']['geometry'],
            'Different replay geometry')
    require(abs(tracker.threshold-lane['support']['support_threshold_n']) < 1e-5 and
            tracker.slip.report()['slip_rule_id'] == RULE_IDS[env.slip_estimator], 'Different mass or detector')
    with np.load(p,allow_pickle=False) as arc:
        pi = (arc['physics_slot']==slot) & (arc['physics_accepted_tick']<=through_tick)
        ai = (arc['action_slot']==slot) & (arc['action_episode_tick']<=through_tick)
        ci = (arc['contact_slot']==slot) & (arc['contact_accepted_tick']<=through_tick)
        phys = {k:arc['physics_'+k][pi] for k in ('accepted_tick','foot_pose','foot_vel','torso_pose','torso_vel',
                'heading_forward_x','route_exit','ascent_levels','nonfoot_upward_load_by_link','foot_surface_load')}
        action_fields = ['episode_tick','command']
        random_spec = lane['course_geometry'].get('command_experiment')
        if random_spec:
            action_fields += ['requested_command','observed_gravity','observed_angular','entry_phase','entry_reason']
            di = (arc['depth_slot']==slot) & (arc['depth_exposure_tick']<=through_tick)
            frames = (arc['depth_exposure_tick'][di],arc['depth_raw_axial_m'][di])
        else:
            frames = ([],[])
        actions = {k:arc['action_'+k][ai] for k in action_fields}
        ct,foot,surfaces,points = (arc['contact_'+k][ci] for k in ('accepted_tick','sensor_id','surface_id','points'))
    require(np.array_equal(phys['accepted_tick'], np.arange(1,through_tick+1)), 'Incomplete accepted prefix')
    initial = lane['initial_state']
    def with_initial(key):
        x=phys[key]
        return np.concatenate((np.asarray(initial[key],dtype=x.dtype)[None], x))
    feet = with_initial('foot_pose')
    vel = with_initial('foot_vel')
    torso = with_initial('torso_pose')
    ticks = actions['episode_tick']
    require(np.array_equal(ticks, np.arange(len(ticks))*10), 'Incomplete policy clock')
    # Branch cases all ended on a loaded-foot slip, so a prior hard impact would contradict their source.
    require(not np.any((foot>=2) & (points[:,0]>0)) and not np.any(phys['nonfoot_upward_load_by_link']>0),
            'Unexpected preterminal nonfoot impact in historical slip case')
    selected = (foot<2) & (points[:,0]>0)
    ct,foot,surfaces,points = ct[selected],foot[selected],surfaces[selected],points[selected]
    order=np.argsort(ct,kind='stable')
    ct,foot,surfaces,points = ct[order],foot[order],surfaces[order],points[order]
    motion=ContactMotion(env.slip_estimator,feet[:-1],feet[1:],vel[:-1],vel[1:],DT)
    bounds=np.searchsorted(ct,np.arange(1,through_tick+2))
    lane_y = lane['lane_world_y_m']
    zero_risk = np.zeros(len(m['physics_joint_order']))
    max_load_error = max_speed_error = 0.
    native_surfaces = [m['surface_names'].index(name) for name in tracker.surfaces]
    for j in range(through_tick):
        tick=j+1
        select=slice(bounds[j], bounds[j+1])
        rows=points[select]
        bodies=foot[select]
        surf=surfaces[select]
        speeds=np.zeros(len(rows))
        for side in (0,1):
            here=bodies==side
            if here.any():
                speeds[here]=motion.tangent_speeds((j,side),rows[here,1:4],rows[here,4:7])
        contacts=[Contact(m['surface_names'][s],int(f),float(row[0]),float(speed),
                          bool(row[6]>=MIN_TOP_NORMAL_Z),tuple(row[1:4]),tuple(row[4:7]),float(row[7]))
                  for f,s,row,speed in zip(bodies,surf,rows,speeds)]
        force, speed_force, _, _ = tracker._collect_contacts(contacts)
        reference=phys['foot_surface_load'][j]
        max_load_error=max(max_load_error,float(abs(force-reference[:,native_surfaces,1].T).max()))
        max_speed_error=max(max_speed_error,float(abs(speed_force-reference[:,native_surfaces,2].T).max()))
        root = torso[tick,:3].copy()
        root[1] -= lane_y
        foot_xyz=feet[tick,:,:3].copy()
        foot_xyz[:,1] -= lane_y
        upright=float(1.-2.*np.sum(torso[tick,4:6]**2))
        cmd=actions['command'][j//10]
        if not random_spec:
            require(np.allclose(tracker.velocity_command(None),cmd,rtol=0,atol=1e-7), 'Changed fixed command chronology')
        # An ascent tracker stores no joint-risk or clipping history. These two scalars only add
        # per-tick training rewards, which are intentionally not reconstructed for physical branching.
        _,terminal=tracker.step(root, phys['torso_vel'][j,:3], upright,contacts,zero_risk,0.,cmd,
                   foot_xyz=foot_xyz, heading_forward_x=float(phys['heading_forward_x'][j]),
                   nonfoot_upward_load_n=0.,nonfoot_support_by_link={},nonfoot_impact=None)
        if terminal and tick!=through_tick:
            raise ValueError(f'Regraded course terminated before requested cutoff: {terminal} at {tick}')
        require(tracker.route_exit_observed==bool(phys['route_exit'][j]), 'Course-exit mismatch')
        if env.slip_estimator==LEGACY:
            require(tracker.up.levels==int(phys['ascent_levels'][j]), 'Legacy ordered-step mismatch')
    require(max_load_error<2e-4, 'Raw normal forces could not reconstruct archived loads')
    report=tracker.report()
    if env.slip_estimator==LEGACY:
        require(max_speed_error<2e-3,'Legacy contact-speed weighted sums differ')
        if through_tick == lane['accepted_ticks']:
            orig=lane['support']
            require(report['outcome']==orig['outcome']=='loaded_foot_slip' and
                    report['slip_violation']['foot']==orig['slip_violation']['foot'] and
                    report['slip_violation']['accepted_tick']==orig['slip_violation']['accepted_tick'] and
                    np.allclose(report['slip_max_contiguous_path_m'],orig['slip_max_contiguous_path_m'],atol=1e-8,rtol=0),
                    'Legacy endpoint differs from source')
    env.command_source, gate_meta=restore_commands(env,lane,actions,ticks,frames,torso,feet,through_tick)
    return dict(through_tick=through_tick,source_receipt=str(path),source_receipt_sha256=path.parent.name,
                source_dataset_sha256=m['dataset']['sha256'],detector=env.slip_estimator,
                max_normal_force_error_n=max_load_error,max_weighted_speed_difference_from_legacy=max_speed_error,
                fixed_or_sensor_commands=gate_meta,guard_report=report)


def audit(study, model, positive=False, output=None):
    """Rebuild both endpoint states for every historical slip admitted by material displacement."""
    import os
    from types import SimpleNamespace

    from simulation.isaaclab.stair_contact_motion import MATERIAL
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import json_value
    from simulation.isaaclab.stair_train import replace_json

    cfg = load_config(model)
    out = output or study / ('material-positive-prefixes' if positive else 'branch-state-reconstruction')
    out.mkdir(exist_ok=True)
    cases = [c for c in json.loads((study/'cases-index.json').read_text())
             if (c['full_prefix_violations']['displacement'] is not None)==positive]
    require(len(cases)==(61 if positive else 33), 'Unexpected historical material-detector cohort')
    proof = []
    for case in sorted(cases,key=lambda c:c['rollout'],reverse=True):
        path = Path(case['receipt'])
        source = json.loads(path.read_text())
        origin = source['lanes'][case['slot']]
        indices = [[source['physics_joint_order'].index(f'{side}_ankle_{axis}_joint') for axis in ('pitch','roll')]
                   for side in ('left','right')]
        for method in ((MATERIAL,) if positive else (MATERIAL,LEGACY)):
            os.environ['G1_STAIR_SLIP_ESTIMATOR'] = method
            course = Course('up',.05,going_m=.26,safe_finish=True)
            # Use the historical external operator clock when no sensor supervisor was attached.
            require(course.command_protocol=='operator-clock-v1', 'Set G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1')
            tracker = CourseTracker(course,case['threshold_n']/.1/9.81,indices)
            env = SimpleNamespace(trackers=[tracker],slip_estimator=method,device='cpu',cfg=cfg)
            witness = case['full_prefix_violations']['displacement']
            terminal_tick = witness['accepted_tick'] if positive else origin['accepted_ticks']
            info = restore_prefix(env,path,slot=case['slot'],through_tick=terminal_tick)
            should_be_active = not positive and method==MATERIAL
            require((info['guard_report']['outcome'] is None)==should_be_active, 'Unexpected regraded endpoint')
            if positive:
                actual = info['guard_report']['slip_violation']
                require(actual['accepted_tick']==terminal_tick and actual['foot']==witness['foot'],
                        'Full guard disagreed with independently recomputed material-displacement slip')
            dst = out/f"{case['rollout']:04}-{method}.json"
            replace_json(dst,json_value(info))
            proof.append(dict(rollout=case['rollout'],method=method,through_tick=info['through_tick'],
                               outcome=info['guard_report']['outcome'],guard_steps=info['guard_report']['gait_checked_ticks'],
                               ascent_levels=info['guard_report']['ascent_levels'],
                               first_stable_support=info['guard_report']['ascent_levels']>=1,
                               all_four_ordered=info['guard_report']['ascent_levels']==4,
                               safe_complete=info['guard_report']['outcome']=='complete',
                               **info['fixed_or_sensor_commands'],path=str(dst),sha256=file_sha256(dst)))
    replace_json(out/'audit.json',dict(cases=len(cases),prefixes=len(proof),proof=proof))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study', type=Path)
    cli.add_argument('--model',type=Path,default=Path('/workspace/stair-model'))
    cli.add_argument('--output', type=Path, help='Optional separate verification output directory')
    cli.add_argument('--positive', action='store_true', help='regrade the 61 material-positive prefixes to their first corrected terminal')
    args=cli.parse_args()
    audit(args.study,args.model,args.positive,args.output)
