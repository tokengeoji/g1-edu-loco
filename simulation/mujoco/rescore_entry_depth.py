# Author: Codex (IIC)
"""Offline stereo and measured-stance replay, with no simulator or terrain inputs in inference."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from entry_camera_gate import camera_mount, torso_estimate


def quat_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def vector(node, attr, fallback):
    return np.fromstring(node.get(attr, fallback), sep=' ')


def loaded_plane(xml, joint_angles, up_pelvis, foot_loads, mount_xyz, load_threshold):
    # This pinned MJCF uses one zero-origin hinge per child and four sole spheres
    # per foot. Work in pelvis-local axes; absolute base position/yaw are unused.
    it = iter(joint_angles)
    poses = {}
    soles = []

    def visit(body, position, rotation):
        for child in body.findall('body'):
            xyz = position + rotation @ vector(child, 'pos', '0 0 0')
            r = rotation @ quat_matrix(vector(child, 'quat', '1 0 0 0'))
            for joint in child.findall('joint'):
                if joint.get('type','hinge') != 'hinge' or np.any(vector(joint,'pos','0 0 0')):
                    raise ValueError('unexpected hinge in calibration')
                axis = vector(joint, 'axis', '0 0 1')
                angle = next(it)/2
                r = r @ quat_matrix(np.r_[np.cos(angle), np.sin(angle)*axis])
            poses[child.get('name')] = xyz, r
            if child.get('name') in ('left_ankle_roll_link','right_ankle_roll_link'):
                balls = [geom for geom in child.findall('geom') if geom.get('type', 'sphere') == 'sphere']
                if len(balls) != 4:
                    raise ValueError('expected four calibrated sole spheres')
                soles.append(min((xyz + r @ vector(g,'pos','0 0 0')) @ up_pelvis - float(g.get('size'))
                                 for g in balls))
            visit(child, xyz, r)
    visit(xml.find(".//worldbody/body[@name='pelvis']"), np.zeros(3), np.eye(3))
    if next(it, None) is not None or len(soles) != 2:
        raise ValueError('pose/calibration mismatch')
    torso_xyz, torso_rot = poses['torso_link']
    up_torso = torso_rot.T @ up_pelvis
    if min(foot_loads) < load_threshold or abs(soles[0]-soles[1]) > .015:
        return up_torso, None
    return up_torso, float(np.mean(soles) - (torso_xyz + torso_rot @ mount_xyz) @ up_pelvis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('handoff', type=Path)
    parser.add_argument('nominal', type=Path)
    parser.add_argument('calibrated_frame', type=Path, help='render metadata from the identical rectified rig')
    parser.add_argument('--xml', type=Path, required=True)
    parser.add_argument('--urdf', type=Path, required=True)
    args = parser.parse_args()
    mount, xml = camera_mount(args.urdf), ET.parse(args.xml)
    camera = json.loads(args.calibrated_frame.read_text())[0]['camera']
    intrinsics = [camera[k] for k in ('fx_px','fy_px','cx_px','cy_px')]
    rows = []
    for row in json.loads((args.handoff/'replay.json').read_text()):
        case = args.nominal/row['case']
        result = json.loads((case/'result.json').read_text())
        with np.load(case/'switch.npz') as capture:
            q = capture['qpos']
        assert hashlib.sha256(q.tobytes()).hexdigest() == row['qpos_sha256']
        # A recorded gravity vector reconstructed from IMU attitude. Only its
        # direction in pelvis coordinates passes to the estimator.
        up, plane = loaded_plane(xml, q[7:], quat_matrix(q[3:7])[2],
                                 result['switch']['min_load_previous_tick_n'], mount[0],
                                 result['score']['strict']['support_threshold_n'])
        with np.load(args.handoff/(row['case']+'.npz')) as image:
            d = image['depth_mm'].astype(float)/1000.
        d[d == 0] = np.nan
        optical, estimate = torso_estimate(d, intrinsics, up, mount, support_z_m=plane)
        error = {k: v-row['expected'][k] if v is not None else None for k,v in estimate.items()}
        rows.append(dict(case=row['case'], mode=row['mode'], course=row['course'], rise_m=row['rise_m'],
                         qpos_sha256=row['qpos_sha256'], support_z_m=plane, optical=optical,
                         estimate=estimate, error=error, expected=row['expected']))
    (args.handoff/'stance-replay.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
