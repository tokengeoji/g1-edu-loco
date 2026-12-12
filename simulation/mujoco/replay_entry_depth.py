# Author: Codex (IIC)
"""Replay real frozen-policy switch poses with the separate D435i stereo model."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from evaluate_entry_depth import HEIGHT, WIDTH, prepare_g1_edu, read_camera, scene
from entry_camera_gate import camera_mount, torso_estimate


def replay(panel, output, urdf, assets):
    parameters = json.loads((panel/'parameters.json').read_text())
    prepare_g1_edu.URDF, prepare_g1_edu.ASSETS = urdf, assets
    mount = camera_mount(urdf)
    terrains = dict(up='stairs', down='stairs_down', continuous='stairs_up_down')
    groups = {}
    for path in sorted(panel.glob('*/result.json')):
        result = json.loads(path.read_text())
        if result['switch'] is not None:
            groups.setdefault((result['course'], result['rise'], result['depth']), []).append((path.parent, result))
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for (course, rise, going), cases in groups.items():
        model, design = scene(terrains[course], rise, going)
        np.testing.assert_allclose(design['start_x_m'], parameters['config']['approach'])
        data = mujoco.MjData(model)
        torso = model.body('torso_link').id
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for case, row in cases:
                switch = row['switch']
                with np.load(case/'switch.npz') as observed:
                    data.qpos[:] = observed['qpos']
                    qhash = hashlib.sha256(data.qpos.tobytes()).hexdigest()
                    assert qhash == switch['pre_qpos_sha']
                mujoco.mj_forward(model, data)
                rotation = data.xmat[torso].reshape(3,3)
                yaw = math.atan2(rotation[1,0], rotation[0,0])
                # Runner records pre-action kinematics. mj_step leaves cached
                # body transforms at the preceding 2 ms tick; qpos is post-step.
                state = [*data.xpos[torso,:2], yaw]
                np.testing.assert_allclose(state, switch['state'][:3], atol=.0005)
                _, depth, optics = read_camera(model, data, renderer, stream='depth')
                encoded = np.rint(np.nan_to_num(depth,nan=0.)*1000.).astype('uint16')
                np.savez_compressed(output/(case.name+'.npz'), depth_mm=encoded)
                intrinsics = [optics[k] for k in ('fx_px','fy_px','cx_px','cy_px')]
                optical, estimate = torso_estimate(depth, intrinsics, rotation[2], mount, diagnostic_unanchored=True)
                expected = dict(distance_m=design['start_x_m']-state[0], normal_heading_deg=-math.degrees(yaw),
                                center_m=-state[1])
                error = {k: v - expected[k] if v is not None else None for k,v in estimate.items()}
                rows.append(dict(case=case.name, time_s=switch['time_s'], course=course, rise_m=rise,
                                 mode=row['mode'], qpos_sha256=qhash, expected=expected, estimate=estimate,
                                 optical=optical, error=error, settled_s=switch['settled_s'],
                                 strict_outcome=row['score']['strict']['outcome']))
    (output/'replay.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--urdf', type=Path, default=prepare_g1_edu.URDF)
    p.add_argument('--assets', type=Path, default=prepare_g1_edu.ASSETS)
    args = p.parse_args()
    replay(**vars(args))
