"""Re-evaluate the isolated waypoint operator and the original v3 gate on identical recorded inputs."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_entry_operator_only import WaypointOperator
from simulation.isaaclab.stair_entry_recovery_panel import compare,digest,score
from simulation.isaaclab.stair_policy import load_config
from simulation.isaaclab.stair_slip import slip_report_valid,MATERIAL_GAIT_RULE_ID


def audit(control,treatment):
    scores=[score(p) for p in (control,treatment)]
    manifest=json.loads(treatment.read_bytes())
    assert manifest['gait_rule_id']==MATERIAL_GAIT_RULE_ID
    camera=load_config(Path('/workspace/stair-model'))['scene']['camera']
    datafile=treatment.parent/manifest['dataset']['path'];assert digest(datafile)==manifest['dataset']['sha256']
    with np.load(datafile,allow_pickle=False) as z:
        f=('action_slot action_episode_tick action_command action_entry_gate_command action_entry_reason action_entry_phase '
           'action_requested_command action_observed_gravity action_observed_angular action_operator_reason '
           'action_body_history action_entry_waypoint_index action_entry_foot_odometry_m action_entry_waypoint_origin_m '
           'physics_slot physics_torso_pose physics_foot_pose depth_slot depth_exposure_tick depth_raw_axial_m').split()
        d={k:z[k] for k in f}
    total=Counter();rows=[]
    for slot,lane in enumerate(manifest['lanes']):
        gate=OrdinalStairEntryReadiness(1,camera);op=WaypointOperator(1)
        phys=d['physics_slot']==slot
        torso=np.concatenate((np.float32([lane['initial_state']['torso_pose']]),d['physics_torso_pose'][phys]))
        feet=np.concatenate((np.float32([lane['initial_state']['foot_pose']]),d['physics_foot_pose'][phys]))
        actions=np.flatnonzero(d['action_slot']==slot);frames=np.flatnonzero(d['depth_slot']==slot);cursor=0
        counts=Counter();hold_idx=[]
        for j in actions:
            t=int(d['action_episode_tick'][j])
            while cursor<len(frames) and d['depth_exposure_tick'][frames[cursor]]<=t:
                frameno=frames[cursor];te=int(d['depth_exposure_tick'][frameno]);cursor+=1
                gate.capture(te,d['depth_raw_axial_m'][frameno:frameno+1],torso[te:te+1,3:],relative_feet(torso[te],feet[te])[None])
            requested=d['action_requested_command'][j:j+1];grav=d['action_observed_gravity'][j:j+1];ang=d['action_observed_angular'][j:j+1]
            fk=relative_feet(torso[t],feet[t])[None];cmd=gate.command(t,requested,grav,ang,fk)
            issued=op.apply(t,gate,cmd,fk,grav,ang)
            counts['decisions']+=1
            counts['v3_gate_command_mismatches']+=int(not np.allclose(cmd[0],d['action_entry_gate_command'][j],rtol=0,atol=2e-6))
            counts['v3_reason_or_phase_mismatches']+=int(gate.last[0]['reason']!=d['action_entry_reason'][j].decode() or gate.phase[0]!=d['action_entry_phase'][j].decode())
            counts['operator_cmd_or_reason_mismatches']+=int(not np.allclose(issued[0],d['action_command'][j],rtol=0,atol=2e-6) or op.reason[0]!=d['action_operator_reason'][j].decode())
            counts['operator_changes']+=int(not np.array_equal(d['action_entry_gate_command'][j],d['action_command'][j]))
            counts['operator_hold']+=int(d['action_operator_reason'][j]==b'operator_waypoint_hold')
            counts['operator_braking']+=int(d['action_operator_reason'][j]==b'operator_waypoint_braking')
            counts['actor_command_mismatch']+=int(not np.array_equal(d['action_body_history'][j,69:72],d['action_command'][j]))
            counts['before_transfer_operator_changes']+=int(gate.phase[0]!='traverse' and not np.array_equal(d['action_entry_gate_command'][j],d['action_command'][j]))
            if d['action_operator_reason'][j]==b'operator_waypoint_hold':
                assert not np.any(d['action_command'][j])
                hold_idx.append(j)
        assert not any(counts[k] for k in ('v3_gate_command_mismatches','v3_reason_or_phase_mismatches','actor_command_mismatch','operator_cmd_or_reason_mismatches','before_transfer_operator_changes')), (slot,counts)
        support=lane['support']
        expected_horizon=30 if lane['course']=='continuous' else 18
        assert lane['course_geometry']['horizon_s']==expected_horizon
        if lane['success']:
            assert support['stopped_s']>=1. and support['bilateral_stop_contact_s']>=1.-.002 and slip_report_valid(support,lane['accepted_ticks'])
        gate_hold=Counter(d['action_entry_reason'][actions].astype(str))
        h=[]
        if hold_idx:
            groups=np.split(hold_idx,np.flatnonzero(np.diff(d['action_episode_tick'][hold_idx])!=10)+1)
            for group in groups:
                first=int(d['action_episode_tick'][group[0]])
                last=min(int(d['action_episode_tick'][group[-1]])+10,lane['accepted_ticks'])
                h.append(dict(start_tick=first,end_tick_exclusive=last,requested_s=(last-first)*.002,torso_x_at_start_m=float(torso[first,0]),true_finish_x_m=lane['course_geometry']['geometry']['finish_x_m']))
        total.update(counts)
        rows.append(dict(slot=slot,course=lane['course'],rise_m=lane['rise_m'],going_m=lane['going_m'],counts=counts,
                         hold_intervals=h,low_toe=gate_hold['low_toe_at_lip'],lost=gate_hold['first_tread_localization_lost'],
                         stable_second=(support['descent_levels'] if lane['course']=='down' else support['ascent_levels'])>=2,
                         got_four_initial_flight=(support['descent_levels'] if lane['course']=='down' else support['ascent_levels'])>=4,
                         stopped_s=support['stopped_s'],bilateral_s=support['bilateral_stop_contact_s'],outcome=lane['outcome']))
    pairing=compare(control,treatment)
    initial=pairing['identical_initial_body_depth_action_request']; assert all(v==75 for v in initial.values()),initial
    diffs={k:dict(Counter(str(l[k])+' -> '+str(r[k]) for l,r in zip(scores[0]['lanes'],scores[1]['lanes']))) for k in ('reached','first_collision','first_stable','safe','outcome')}
    for s in scores:
        s['stable_second']=sum((r['ordered_down'] if r['course']=='down' else r['ordered_up'])>=2 for r in s['lanes'])
        s['four_first_flight']=sum((r['ordered_down'] if r['course']=='down' else r['ordered_up'])>=4 for r in s['lanes'])
    return dict(receipts=[str(control),str(treatment)],checkpoints=[s['checkpoint_sha256'] for s in scores],
                receipts_sha256=[digest(control),digest(treatment)],datasets_sha256=[s['dataset_sha256'] for s in scores],
                seed=scores[0]['seed'],same_initial=initial,
                arm_metrics=[{k:s[k] for k in ('mode','overall','by_course','stable_second','four_first_flight')} for s in scores],
                transitions=diffs,cpu_replay=total,lanes=rows)


if __name__=='__main__':
    a,b,out=map(Path,sys.argv[1:]);out.write_text(json.dumps(audit(a,b),indent=2,allow_nan=False)+'\n')
