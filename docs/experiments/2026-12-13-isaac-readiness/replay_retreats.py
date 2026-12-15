"""Run both recovery gates on identical frozen v4 sensor inputs in each recorded reverse lane."""
import argparse
from pathlib import Path
import json
import numpy as np
from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_readiness_v4 import WaypointEntryReadiness
from simulation.isaaclab.stair_entry_recovery_panel import digest
from simulation.isaaclab.stair_policy import load_config


def audit(receipt):
    manifest=json.loads(receipt.read_bytes()); data=receipt.parent/manifest['dataset']['path']
    assert digest(receipt)==receipt.parent.name and digest(data)==manifest['dataset']['sha256']
    camera=load_config(Path('/workspace/stair-model'))['scene']['camera']
    with np.load(data,allow_pickle=False) as z:
        fields=('action_slot action_episode_tick action_entry_reason action_requested_command action_command '
                'action_observed_gravity action_observed_angular physics_slot physics_accepted_tick physics_foot_pose '
                'physics_torso_pose depth_slot depth_exposure_tick depth_raw_axial_m').split()
        cols={k:z[k] for k in fields}
    rows=[]
    for slot in np.unique(cols['action_slot'][cols['action_entry_reason']==b'retreat_on_departure']):
        lane=manifest['lanes'][slot]
        actions=np.flatnonzero(cols['action_slot']==slot)
        frames=np.flatnonzero(cols['depth_slot']==slot); cursor=0
        phys=cols['physics_slot']==slot
        assert np.array_equal(cols['physics_accepted_tick'][phys],np.arange(1,lane['accepted_ticks']+1))
        torso=np.concatenate((np.float32([lane['initial_state']['torso_pose']]),cols['physics_torso_pose'][phys]))
        feet=np.concatenate((np.float32([lane['initial_state']['foot_pose']]),cols['physics_foot_pose'][phys]))
        gates=[WaypointEntryReadiness(1,camera,recover_to_view=profile) for profile in (False,True)]
        changes=0; first=None; errors=0
        for j in actions:
            tick=int(cols['action_episode_tick'][j])
            while cursor<len(frames) and cols['depth_exposure_tick'][frames[cursor]]<=tick:
                frame=frames[cursor]; t=int(cols['depth_exposure_tick'][frame]); cursor+=1
                for gate in gates:
                    gate.capture(t,cols['depth_raw_axial_m'][frame:frame+1],torso[t:t+1,3:],
                                 relative_feet(torso[t],feet[t])[None])
            inputs=(tick,cols['action_requested_command'][j:j+1],cols['action_observed_gravity'][j:j+1],
                    cols['action_observed_angular'][j:j+1],relative_feet(torso[tick],feet[tick])[None])
            old,new=[g.command(*inputs)[0] for g in gates]
            if not np.allclose(old,cols['action_command'][j],atol=2e-6,rtol=0) or gates[0].last[0]['reason']!=cols['action_entry_reason'][j].decode():
                errors+=1
            if not np.allclose(old,new,atol=2e-6,rtol=0):
                changes+=1
                if first is None:
                    first=dict(tick=tick,v4=old.tolist(),v5=new.tolist(),reasons=[g.last[0]['reason'] for g in gates])
        rows.append(dict(slot=int(slot),course=lane['course'],rise_m=lane['rise_m'],going_m=lane['going_m'],
                         v4_actual_terminal=lane['outcome'],decisions=len(actions),v4_reproduction_errors=errors,
                         numerical_command_changes=changes,first=first))
    return dict(receipt=str(receipt),receipt_sha256=digest(receipt),dataset_sha256=manifest['dataset']['sha256'],lanes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();args.output.write_text(json.dumps(audit(args.receipt),allow_nan=False,indent=2)+'\n')
