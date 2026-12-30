# Author: Codex (IIC)
"""G1 EDU sole midpoints from serial joint angles and the torso IMU."""
from math import cos, hypot, sin

import numpy as np


def _rx(angle, point):
    x, y, z = point
    c, s = cos(angle), sin(angle)
    return x, c*y - s*z, s*y + c*z


def _ry(angle, point):
    x, y, z = point
    c, s = cos(angle), sin(angle)
    return c*x + s*z, y, c*z - s*x


def _rz(angle, point):
    x, y, z = point
    c, s = cos(angle), sin(angle)
    return c*x - s*y, s*x + c*y, z


# Unitree G1 29-DoF leg and waist joint origins, axes and torso IMU frame
# https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.urdf#L55-L611
def _midpoint(leg, side):
    """Transform the mean of the four sole sphere bottoms back to the pelvis."""
    pitch, roll, yaw, knee, ankle_pitch, ankle_roll = leg
    x, y, z = _rx(ankle_roll, (.035, 0., -.035))
    x, y, z = _ry(ankle_pitch, (x, y, z - .017558))
    x, y, z = _ry(knee + .1749, (x, y - side*.000094445, z - .30001))
    x, y, z = _rz(yaw, (x - .078273, y + side*.0021489, z - .17734))
    x, y, z = _ry(-.1749, _rx(roll, (x + .025001, y, z - .12412)))
    x, y, z = _ry(pitch, (x, y + side*.052, z - .030465))
    return x, y + side*.064452, z - .1027


def soles(q, torso_wxyz):
    """Return left and right (forward, up) in metres relative to the pelvis.

    q uses the SDK2 29-axis PR slot order. The horizontal axis follows the
    pelvis heading. Heights are relative and cannot establish ground contact.
    """
    q = np.asarray(q, dtype=float)
    quat = np.asarray(torso_wxyz, dtype=float)
    if q.shape != (29,) or not np.isfinite(q).all() or quat.shape != (4,):
        raise ValueError("29축 관절각 또는 몸통 IMU 형식 오류")
    norm = np.linalg.norm(quat)
    if not .98 <= norm <= 1.02:
        raise ValueError("몸통 IMU 쿼터니언 오류")
    w, x, y, z = (quat/norm).tolist()
    q = q.tolist()
    # Express world up in the torso frame, then in the pelvis frame.
    up = (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y))
    ux, uy, uz = _rz(q[12], _rx(q[13], _ry(q[14], up)))
    horizontal = hypot(uy, uz)
    if horizontal < 1.e-6:
        raise ValueError("골반 전방 수평축 미확인")

    def project(leg, side):
        px, py, pz = _midpoint(leg, side)
        height = ux*px + uy*py + uz*pz
        return (px - ux*height)/horizontal, height

    return project(q[:6], 1), project(q[6:12], -1)
