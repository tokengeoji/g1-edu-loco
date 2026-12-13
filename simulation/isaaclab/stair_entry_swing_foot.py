# Author: Codex (IIC)
"""Frozen G1 experiment that uses observed liftoff to correct the first ascent swing foot."""
import numpy as np

from simulation.isaaclab.stair_entry_readiness import _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness


# Five 5 mm sole spheres in the ankle-roll frame. The sole box spans
# x = [-.040, .110], y = ±.030, z = [-.0235, -.0085].
_SPHERES = [(-.05, -.025, -.030), (-.05, .025, -.030), (.12, -.03, -.030),
            (.12, .03, -.030), (.14, 0., -.028)]
_POINTS = np.array(_SPHERES + [(x, y, z) for x in (-.040, .110) for y in (-.030, .030)
                              for z in (-.0235, -.0085)])
_RADIUS = np.r_[np.full(5, .005), np.zeros(8)]


def observed_swing(lead, sole_height, previous_separation):
    """Identify an advancing airborne sole and a low stance sole safely behind the lip."""
    side = int(np.argmax(sole_height))
    stance = 1 - side
    if (abs(sole_height[stance]) <= .012 and sole_height[side] >= .018
            and lead[stance] < -.035 and -.18 < lead[side] < .012
            and lead[side] - lead[stance] > previous_separation[side] + .003):
        return side
    return None


class ObservedSwingFootReadiness(OrdinalStairEntryReadiness):
    def __init__(self, count, camera):
        super().__init__(count, camera)
        self.previous_separation = [None] * count

    def _decision(self, i, tick, request, gravity, angular, feet):
        previous_foot = self.swing[i]
        observed = None
        target = self.tread[i]
        previous = self.previous_separation[i]
        self.previous_separation[i] = None
        if (self.phase[i] == "step" and target is not None and target.rise > 0 and request[0] > 0
                and 0 <= tick - target.last_observed_tick <= self.max_target_age_ticks
                and 0 <= tick - self.frame_tick <= 25 and self.valid_frame[i]
                and -gravity[2] >= .94 and np.isfinite(gravity).all() and np.linalg.norm(angular[:2]) < 1.7
                and feet.shape == (2, 7) and np.isfinite(feet).all()):
            points = (feet[:, None, :3] + _rotate(feet[:, None, 3:], _POINTS)) @ _level_basis(-gravity)
            axis = np.hypot(1., target.slope)
            lead = np.max((points[:, :, 0] - target.slope * points[:, :, 1] - target.front) / axis
                          + _RADIUS, axis=1)
            height = (points[:, :, 2] - _RADIUS).min(axis=1) - (target.target_z - target.rise)
            separation = lead - lead[::-1]
            self.previous_separation[i] = (tick, separation)
            if previous is not None and tick == previous[0] + 10:
                observed = observed_swing(lead, height, previous[1])
                if observed is not None:
                    self.swing[i] = observed
        command = super()._decision(i, tick, request, gravity, angular, feet)
        self.last[i].update(previous_swing_foot=previous_foot, observed_liftoff_foot=observed)
        return command
