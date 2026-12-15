"""Recompute the first modified command on the original frozen deadline trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np
from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_planted_restart import PlantedRestartReadiness
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_policy import load_config


def replay(path, model):
    receipt = json.loads(path.read_bytes()); data_path = path.parent / receipt['dataset']['path']
    assert file_sha256(path) == path.parent.name and file_sha256(data_path) == receipt['dataset']['sha256']
    with np.load(data_path) as z:
        keys = ('action_slot','action_episode_tick','action_command','action_requested_command','action_observed_gravity',
                'action_observed_angular','physics_slot','physics_torso_pose','physics_foot_pose','physics_foot_surface_load',
                'depth_slot','depth_exposure_tick','depth_raw_axial_m')
        data = {key:z[key] for key in keys}
    camera = load_config(model)['scene']['camera']; rows = []
    for lane in receipt['lanes']:
        if lane['outcome'] != 'deadline':
            continue
        slot = lane['slot']; phys = data['physics_slot'] == slot
        torso = np.concatenate((np.float32([lane['initial_state']['torso_pose']]),data['physics_torso_pose'][phys]))
        feet = np.concatenate((np.float32([lane['initial_state']['foot_pose']]),data['physics_foot_pose'][phys]))
        load = data['physics_foot_surface_load'][phys][:,:,:,1].sum(axis=2)
        exposures = np.flatnonzero(data['depth_slot'] == slot); cursor = 0
        control, candidate = OrdinalStairEntryReadiness(1, camera), PlantedRestartReadiness(1, camera)
        row = dict(slot=slot, course=lane['course'], rise_m=lane['rise_m'], going_m=lane['going_m'], first_command_change=None)
        for j in np.flatnonzero(data['action_slot'] == slot):
            tick = int(data['action_episode_tick'][j])
            while cursor<len(exposures) and data['depth_exposure_tick'][exposures[cursor]] <= tick:
                exp = exposures[cursor]; t = int(data['depth_exposure_tick'][exp]); cursor += 1
                local = relative_feet(torso[t],feet[t])[None]
                for gate in (control,candidate):
                    gate.capture(t, data['depth_raw_axial_m'][exp:exp+1],torso[t:t+1,3:], local)
            inputs = (tick,data['action_requested_command'][j:j+1],data['action_observed_gravity'][j:j+1],
                      data['action_observed_angular'][j:j+1],relative_feet(torso[tick],feet[tick])[None])
            old, new = [gate.command(*inputs)[0] for gate in (control, candidate)]
            np.testing.assert_allclose(old,data['action_command'][j],rtol=0,atol=2e-6)
            if not np.array_equal(old,new):
                assert control.last[0]['reason']=='low_toe_at_lip' and candidate.last[0]['reason']=='planted_toe_restart'
                assert old[0]==0 and (old[1:]==new[1:]).all()
                row['first_command_change'] = dict(tick=tick, old_vx=float(old[0]), new_vx=float(new[0]),
                                                   loads_n=load[tick-1].tolist(),side=control.swing[0])
                break
        rows.append(row)
    return dict(receipt=str(path),receipt_sha256=file_sha256(path),dataset_sha256=receipt['dataset']['sha256'],lanes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(replay(a.receipt, Path('/workspace/stair-model')),indent=2)+'\n')
