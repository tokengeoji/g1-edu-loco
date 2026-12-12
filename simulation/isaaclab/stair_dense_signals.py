# Author: Codex (IIC)
"""Independent, cost-only swing-clearance and delivered-speed comparisons for training."""
import os

import numpy as np

from simulation.isaaclab.stair_first_step_credit import toe_positions

CLEARANCE = "swing-clearance-v1"
SPEED = "forward-speed-v1"
SPEC = {CLEARANCE: {"lookahead_m": .060, "clearance_margin_m": .025, "max_cost_per_forward_m": .50},
        SPEED: {"deadband_m_s": .05, "saturating_error_m_s": .35, "max_cost_per_s": .10}}


def dense_profile():
    mode = os.environ.get("G1_STAIR_DENSE_PROFILE", "off")
    if mode not in ("off", CLEARANCE, SPEED):
        raise ValueError(f"Unknown dense training term {mode!r}")
    return mode


def sole_spheres(shapes):
    """Actual enabled toe and heel sphere centers/radii in the link frame, including lateral pairs."""
    feet = []
    for foot in shapes:
        spheres = sorted(((*offset.tolist(), size * np.linalg.norm(linear[0])) for linear, offset, size, sphere in foot
                          if sphere), key=lambda row: tuple(row[:3]))
        if len(spheres) != 5 or sum(s[0] > 0 for s in spheres) != 3 or sum(s[0] < 0 for s in spheres) != 2:
            raise ValueError("Expected the G1's three forefoot and two heel sphere colliders")
        feet.append(spheres)
    return np.asarray(feet)


def edge_table(courses):
    edges = []
    for course in courses:
        boxes = sorted(course.boxes, key=lambda box: box["pos"][0])
        lane = []
        for before, after in zip(boxes, boxes[1:]):
            x = before["pos"][0] + before["size"][0]
            right_face = after["pos"][0] - after["size"][0]
            a, b = (box["pos"][2] + box["size"][2] for box in (before, after))
            if abs(a-b) <= 1e-6:
                continue
            if abs(x-right_face) > 1e-5:
                raise ValueError("A walking-surface step has a gap in the physical geometry")
            lane.append((x, max(a, b), np.sign(b-a)))
        if not lane:
            raise ValueError("A stair clearance cost requires an actual riser")
        edges.append(lane)
    table = np.zeros((len(edges), max(map(len, edges)), 3))
    for index, lane in enumerate(edges):
        table[index,:len(lane)] = lane
    return table


def body_heading_velocity(quaternion, velocity):
    """Horizontal ground velocity along the body's heading, including during alignment commands."""
    q = np.asarray(quaternion)
    w, x, y, z = q.T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return velocity[:,0]*np.cos(yaw) + velocity[:,1]*np.sin(yaw)


class DenseSignal:
    def __init__(self, mode, edges=None, spheres=None):
        self.mode = mode
        self.edges = edges
        self.spheres = spheres

    def costs(self, before, after, loads, thresholds, vx, cmd):
        """Evaluate accepted 2 ms rows; axis 0 is either different lanes or ticks of the same lane."""
        forward = cmd[:, 0]
        if self.mode == SPEED:
            error = np.abs(vx-forward)
            cfg = SPEC[SPEED]
            scaled = (error-cfg["deadband_m_s"])/(cfg["saturating_error_m_s"]-cfg["deadband_m_s"])
            return -cfg["max_cost_per_s"] * .002 * np.clip(scaled,0,1)
        cfg = SPEC[CLEARANCE]
        xyz, radius = self.spheres[..., :3], self.spheres[..., 3]
        n = len(forward)
        centers = [toe_positions(np.broadcast_to(pose[:,:,None,:], (n,2,5,7)), xyz) for pose in (before,after)]
        now = centers[1]
        # Use the sphere's physical horizontal extreme in the direction of the limb's relevant end.
        # The lowest point is an exact vertical support point and a conservative approach clearance.
        axis = np.sign(xyz[..., 0])
        edges = self.edges[:,None,None,:,:]
        dx_before, dx_after = [center[...,0,None] + (axis*radius)[...,None] - edges[...,0] for center in centers]
        lower, upper = -cfg["lookahead_m"], radius[...,None]
        travel = np.maximum(0., np.clip(dx_after,lower,upper) - np.clip(dx_before,lower,upper))
        z_lower = now[...,2,None] - radius[...,None]
        deficit = np.clip((edges[...,1]+cfg["clearance_margin_m"]-z_lower) / cfg["clearance_margin_m"], 0., 1.)
        # Three front spheres for rising edges and the two trailing heel spheres for falling edges.
        gap_cost = np.where(axis[...,None] == edges[...,2], travel * deficit, 0.)
        # A swing foot can approach the same edge with several collider spheres. Count it once.
        foot_cost = gap_cost.max(axis=(2,3)) * (loads < thresholds[:,None])
        return -cfg["max_cost_per_forward_m"] * foot_cost.sum(axis=1)
