"""Replay signed material310 downhill sensor frames at every command and classify retreat predicates."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_readiness import _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v4 import WaypointEntryReadiness
from simulation.isaaclab.stair_policy import load_config


class InspectGate(WaypointEntryReadiness):
    def _on_departure(self,i,target,feet,gravity):
        axes = _level_basis(-gravity)
        toe = (feet[:,:3]+_rotate(feet[:,3:],np.array([.145,0.,-.028])))@axes
        heel = (feet[:,:3]+_rotate(feet[:,3:],np.array([-.050,0.,-.035])))@axes
        distance = toe[:,0] - target.slope*toe[:,1] - target.front
        height = np.minimum(toe[:,2]-.005,heel[:,2]) - (target.target_z-target.rise)
        flags = dict(already_crossed=bool(self.crossed[i].any()),toe_past_margin=bool((distance>=.012).any()),
                     sole_height_outside=bool((np.abs(height)>=.023).any()))
        passed=super()._on_departure(i,target,feet,gravity)
        assert passed== (not any(flags.values()))
        self.decision_tests.append(dict(**flags,toe_relative_m=distance.tolist(),height_error_m=height.tolist(),allowed=passed))
        return passed


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def audit(receipt):
    record=json.loads(receipt.read_bytes());raw=receipt.parent/record['dataset']['path']
    if digest(receipt)!=receipt.parent.name or digest(raw)!=record['dataset']['sha256']:
        raise ValueError('Trace digest mismatch')
    camera=load_config(Path('/workspace/stair-model'))['scene']['camera']
    cols=('action_slot action_episode_tick action_entry_reason action_requested_command action_command '
          'action_observed_gravity action_observed_angular physics_slot physics_accepted_tick physics_foot_pose '
          'physics_torso_pose physics_descent_levels physics_foot_surface_load depth_slot depth_exposure_tick depth_raw_axial_m').split()
    with np.load(raw,allow_pickle=False) as z:
        data={k:z[k] for k in cols}
    rows=[]
    for lane in record['lanes']:
        if lane['course']!='down': continue
        i=lane['slot'];phys=data['physics_slot']==i;act=np.flatnonzero(data['action_slot']==i)
        frames=np.flatnonzero(data['depth_slot']==i);cursor=0
        torso=np.concatenate((np.float32([lane['initial_state']['torso_pose']]),data['physics_torso_pose'][phys]))
        feet=np.concatenate((np.float32([lane['initial_state']['foot_pose']]),data['physics_foot_pose'][phys]))
        assert np.array_equal(data['physics_accepted_tick'][phys],np.arange(1,len(torso)))
        geom=lane['course_geometry']['geometry']; sup=lane['support']
        surface_force = data['physics_foot_surface_load'][phys]
        load = surface_force[:,:,record['surface_names'].index('iic_tread_4')]
        eligible=(load[:,:,1]>=sup['support_threshold_n'])&(load[:,:,2]<=.20*load[:,:,1])
        streak=np.zeros(2,int); max_streak=np.zeros(2,int)
        for sample in eligible:
            streak=(streak+1)*sample;max_streak=np.maximum(max_streak,streak)
        new=lane['course_geometry']['command_experiment']['mode']=='random-speed-entry-v5'
        gate=InspectGate(1,camera,recover_to_view=new)
        row=dict(slot=i,rise_m=lane['rise_m'],going_m=lane['going_m'],outcome=lane['outcome'],decisions=len(act),
                 reproduced=0,max_command_error=0.,blocked=0,max_block_ticks=0,retreat_calls=0,
                 predicate_combinations=Counter(),long_wait_without_call=Counter(),retreat_commands=0,
                 descent_levels=sup['descent_levels'],last_tread_max_stance_ms=(2*max_streak).tolist(),
                 final_x_m=float(torso[-1,0]),finish_x_m=geom['finish_x_m'],
                 stable_landing_seen_s=sup['landing_first_reached_s'],bilateral_stop_s=sup['stopped_s'])
        for j in act:
            t=int(data['action_episode_tick'][j])
            while cursor<len(frames) and data['depth_exposure_tick'][frames[cursor]]<=t:
                f=frames[cursor];dt=int(data['depth_exposure_tick'][f]);cursor+=1
                gate.capture(dt,data['depth_raw_axial_m'][f:f+1],torso[dt:dt+1,3:],relative_feet(torso[dt],feet[dt])[None])
            gate.decision_tests=[]
            cmd=gate.command(t,data['action_requested_command'][j:j+1],data['action_observed_gravity'][j:j+1],
                             data['action_observed_angular'][j:j+1],relative_feet(torso[t],feet[t])[None])[0]
            reason=gate.last[0]['reason']
            error=float(np.max(np.abs(cmd-data['action_command'][j])))
            row['max_command_error']=max(row['max_command_error'],error)
            if reason==data['action_entry_reason'][j].decode() and error<=2e-6: row['reproduced']+=1
            if gate.block_start[0] is not None:
                wait=t-gate.block_start[0]
                row['max_block_ticks']=max(row['max_block_ticks'],int(wait));row['blocked']+=1
                if wait>=125 and not gate.decision_tests:
                    why='no_target' if gate.tread[0] is None else 'not_fresh' if not gate.valid_frame[0] or t-gate.frame_tick>25 else 'other_outer_gate'
                    row['long_wait_without_call'][why]+=1
            for f in gate.decision_tests:
                row['retreat_calls']+=1
                flags='+'.join(k for k in ('already_crossed','toe_past_margin','sole_height_outside') if f[k]) or 'allowed'
                row['predicate_combinations'][flags]+=1
                if 'first_predicate' not in row:
                    world_toe = feet[t,:,:3] + _rotate(feet[t,:,3:],np.array([.145,0.,-.028]))
                    top = surface_force[t-1,:,:,1]
                    loaded = {name:top[:,s].tolist() for s,name in enumerate(record['surface_names'])
                              if np.any(top[:,s] > 0.)}
                    row['first_predicate'] = dict(tick=t,**f,
                        world_toe_x_minus_true_first_lip_m=(world_toe[:,0]-geom['start_x_m']).tolist(),
                        top_load_n_left_right=loaded, support_threshold_n=sup['support_threshold_n'],
                        descent_levels=int(data['physics_descent_levels'][phys][t-1]))
                    row['reasons_from_first_retreat_check'] = dict(Counter(
                        data['action_entry_reason'][k].decode() for k in act if k >= j))
            row['retreat_commands']+=int(reason=='retreat_on_departure')
            if reason in ('operator_waypoint_braking','operator_waypoint_hold') and reason not in row:
                row[reason]=dict(tick=t,x_m=float(torso[t,0]),distance_from_finish_m=float(torso[t,0]-geom['finish_x_m']),
                                 measured_odometry_m=float(gate.odometry[0].distance),measured_origin_m=float(gate.origin[0]),
                                 descent_levels=int(data['physics_descent_levels'][phys][t-1]),
                                 foot_x_m=feet[t,:,0].tolist(),last_tread_end_x_m=geom['end_x_m'])
        rows.append(row)
    return dict(receipt=str(receipt),receipt_sha256=receipt.parent.name,raw=str(raw),raw_sha256=record['dataset']['sha256'],
                checkpoint_sha256=record['checkpoint_sha256'],mode=record['lanes'][0]['course_geometry']['command_protocol'],lanes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(audit(a.receipt),indent=2,allow_nan=False)+'\n')
