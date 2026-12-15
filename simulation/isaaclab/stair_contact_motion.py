"""Per-tick motion of the same sole material point against a stationary collider."""
import os

import numpy as np

LEGACY = "prior-twist-v1"
POST = "post-twist-v2"
MATERIAL = "material-displacement-v2"
RULE_IDS = {
    LEGACY: "per-foot-loaded-slip-500hz-v1",
    POST: "per-foot-loaded-slip-500hz-post-twist-v2",
    MATERIAL: "per-foot-loaded-slip-500hz-material-displacement-v2",
}


def configured_estimator():
    method = os.environ.get("G1_STAIR_SLIP_ESTIMATOR", LEGACY)
    if method not in RULE_IDS:
        raise ValueError(f"Unknown G1_STAIR_SLIP_ESTIMATOR: {method!r}")
    return method


def estimator_from_rule(rule_id):
    for method, identifier in RULE_IDS.items():
        if identifier == rule_id:
            return method
    raise ValueError(f"Unknown loaded foot slip rule: {rule_id!r}")


def rotation_wxyz(q):
    """Link-to-world rotation of a normalized Isaac Lab quaternion."""
    w, x, y, z = np.moveaxis(np.asarray(q, dtype=np.float64), -1, 0)
    values = (1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
              2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
              2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))
    return np.stack(values, axis=-1).reshape(w.shape + (3, 3))


class ContactMotion:
    """Batch foot states once and evaluate solver points on a single foot at a time."""

    def __init__(self, method, previous_pose, current_pose, previous_velocity, current_velocity, dt):
        self.method = method
        if method == MATERIAL:
            # For row vectors, a current world offset maps to the prior world frame via R1 R0^T.
            # Form the difference before multiplying the offset to avoid cancellation.
            self.origin = np.asarray(current_pose[..., :3], dtype=np.float64)
            self.translation = self.origin - np.asarray(previous_pose[..., :3], dtype=np.float64)
            r0 = rotation_wxyz(previous_pose[..., 3:])
            r1 = rotation_wxyz(current_pose[..., 3:])
            self.rotation_delta = r1 @ (r1 - r0).swapaxes(-1, -2)
            self.dt = dt
        elif method in (LEGACY, POST):
            self.origin = (previous_pose if method == LEGACY else current_pose)[..., :3]
            self.velocity = previous_velocity if method == LEGACY else current_velocity
        else:
            raise ValueError(f"Unknown contact motion estimator: {method!r}")

    def tangent_speeds(self, foot, points, normals, *, include_horizontal=False):
        if self.method == MATERIAL:
            delta = self.translation[foot] + (points - self.origin[foot]) @ self.rotation_delta[foot]
            velocity = delta / self.dt
        else:
            twist = self.velocity[foot]
            velocity = twist[:3] + np.cross(twist[3:], points - self.origin[foot])
        tangent = velocity - normals * (velocity * normals).sum(axis=-1, keepdims=True)
        speeds = np.linalg.norm(tangent, axis=-1)
        if include_horizontal:
            return speeds, np.linalg.norm(velocity[..., :2], axis=-1)
        return speeds
