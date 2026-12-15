# Author: Codex (IIC)
"""Convert a stereo observation to a torso-relative alignment error using mount and gravity."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from g1stairs.geometry.entry_edge import estimate_entry


def camera_mount(urdf):
    origin = ET.parse(urdf).find("joint[@name='d435_joint']/origin")
    xyz = np.fromstring(origin.get('xyz'), sep=' ')
    roll, pitch, yaw = np.fromstring(origin.get('rpy'), sep=' ')
    if roll != 0. or yaw != 0.:
        raise ValueError('expected the pitch-only pinned virtual camera mount')
    c, s = np.cos(pitch), np.sin(pitch)
    optical_to_torso = np.array([[0., -s, c], [-1., 0., 0.], [0., -c, -s]])
    return xyz, optical_to_torso


def torso_estimate(depth, intrinsics, torso_up, mount, *, support_z_m=None, diagnostic_unanchored=False):
    observation = estimate_entry(depth, *intrinsics, support_z_m=support_z_m,
                                 diagnostic_unanchored=diagnostic_unanchored)
    result = dict(distance_m=None, normal_heading_deg=None, center_m=None)
    if observation['distance_m'] is None:
        return observation, result
    xyz, rotation = mount
    optical_up = rotation.T @ torso_up
    forward = np.array([0., 0., 1.]) - optical_up * optical_up[2]
    forward /= np.linalg.norm(forward)
    optical_level = np.stack((forward, np.cross(optical_up, forward)))
    body_forward = optical_level @ rotation.T[:, 0]
    camera_offset = optical_level @ rotation.T @ xyz
    heading = np.radians(observation['normal_heading_deg'])
    normal = np.array([np.cos(heading), np.sin(heading)])
    result['distance_m'] = float(observation['distance_m'] + normal @ camera_offset)
    result['normal_heading_deg'] = float(np.degrees(heading - np.arctan2(body_forward[1], body_forward[0])))
    if observation['center_m'] is not None:
        tangent = np.array([-normal[1], normal[0]])
        result['center_m'] = float(observation['center_m'] + tangent @ camera_offset)
    return observation, result
