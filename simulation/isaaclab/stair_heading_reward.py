# Author: Codex (IIC)
"""Training costs for facing and following the straight, world +X stair centerline."""
import numpy as np

from simulation.isaaclab.stair_course import PHYSICS_DT
from simulation.isaaclab.stair_heading_phase import HEADING_REWARD_SPEC, HEADING_V2, heading_spec


HEADING_TERMS = ("torso_heading", "lateral_drift", "lateral_sway")

def _yaw(quat):
    """Yaw of the torso forward axis, using wxyz orientations."""
    w, x, y, z = np.asarray(quat, dtype=np.float64).T
    return np.arctan2(2. * (w*z + x*y), w*w + x*x - y*y - z*z)


def _circular(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class StairHeadingReward:
    def __init__(self, reset_poses, lane_centers, profile=True):
        self.spec = spec = heading_spec(profile)
        self.uncapped = spec['mode'] == HEADING_V2
        poses = np.asarray(reset_poses)
        self.centers = np.asarray(lane_centers, dtype=np.float64)
        if poses.shape != (len(self.centers), 7) or not np.isfinite(poses).all() or not np.isfinite(self.centers).all():
            raise ValueError("Expected finite per-lane reset torso poses and stair centers")
        self.filtered_yaw = _yaw(poses[:, 3:])
        self.filtered_y = poses[:, 1] - self.centers
        self.peaks = np.zeros((len(poses), 2), dtype=np.float64)
        self.alpha = -np.expm1(-PHYSICS_DT / spec["filter_time_constant_s"])
        self.peak_decay = np.exp(-PHYSICS_DT / spec["peak_decay_time_s"])
        self.deadbands = np.array([np.deg2rad(spec["yaw_deadband_deg"]), spec["drift_deadband_m"], spec["sway_deadband_m"]])
        ref = "reference" if self.uncapped else "saturation"
        rate = "reference" if self.uncapped else "max"
        self.spans = np.array([np.deg2rad(spec[f"yaw_{ref}_deg"]), spec[f"drift_{ref}_m"], spec[f"sway_{ref}_m"]]) - self.deadbands
        self.cost_per_tick = -PHYSICS_DT * np.array([spec[f"{term}_{rate}_cost_per_s"] for term in ("yaw", "drift", "sway")])

    def action_penalties(self, torso_poses, accepted_ticks, requested_command):
        """Integrate three signed costs through the last admitted substep of each lane."""
        ticks = np.asarray(accepted_ticks)
        poses = np.asarray(torso_poses)
        commands = np.asarray(requested_command)
        if (poses.shape != (len(poses), len(self.centers), 7) or commands.shape != (len(self.centers), 3)
                or ticks.shape != self.centers.shape or ticks.dtype.kind not in "iu"
                or (ticks < 0).any() or (ticks > len(poses)).any()):
            raise ValueError("Heading inputs differ from the admitted per-lane physics clocks")
        forward = commands[:, 0] >= 0 if self.uncapped else commands[:, 0] > 0
        straight = forward & (commands[:, 1:] == 0).all(axis=1)
        costs = np.zeros((len(ticks), len(HEADING_TERMS)))
        for substep, row in enumerate(poses):
            lanes = ticks > substep
            admitted = row[lanes]
            if not np.isfinite(admitted).all():
                raise ValueError("Nonfinite accepted torso pose")
            yaw = self.filtered_yaw[lanes]
            yaw = _circular(yaw + self.alpha * _circular(_yaw(admitted[:, 3:]) - yaw))
            self.filtered_yaw[lanes] = yaw
            y = admitted[:, 1] - self.centers[lanes]
            self.filtered_y[lanes] += self.alpha * (y - self.filtered_y[lanes])
            residual = y - self.filtered_y[lanes]
            # Both signs must have occurred recently. A steady drift in either direction
            # has a small opposite peak and accrues only the corresponding centerline cost.
            peaks = np.maximum(self.peak_decay * self.peaks[lanes], np.column_stack((residual, -residual)))
            self.peaks[lanes] = peaks
            errors = np.column_stack((np.abs(yaw), np.abs(self.filtered_y[lanes]), np.min(peaks, axis=1)))
            excess = np.maximum((errors - self.deadbands) / self.spans, 0.)
            if not self.uncapped:
                np.minimum(excess, 1., out=excess)
            costs[lanes] += self.cost_per_tick * excess * straight[lanes, None]
        return costs
