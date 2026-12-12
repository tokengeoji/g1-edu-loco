# Author: Codex (IIC)
"""Single frozen-policy intervention for a low-toe hold persisting after touchdown."""
import numpy as np

from simulation.isaaclab.stair_entry_readiness import _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness


class PlantedToeRestart:
    """A single 240 ms command window, rechecked every 20 ms against the observed first lip."""
    def __init__(self):
        self.previous = None
        self.quiet_steps = 0
        self.start = None

    def allow(self, tick, side, gaps, heights):
        # Gaps are positive behind the lip. Heights refer to the measured departure plane.
        # Matching the same sole landmark at adjacent observations rejects a swinging toe.
        current = np.stack((gaps, heights), axis=1)
        previous = self.previous
        self.previous = (tick, side, current)
        valid = (previous is not None and previous[0]+10 == tick and previous[1] == side
                 and np.isfinite(current).all() and np.all(gaps >= .035)
                 and abs(heights[side]) <= .012)
        if not valid:
            self.quiet_steps = 0
            return False
        change = current - previous[2]
        if self.start is None:
            settled = (np.all(np.abs(heights) <= .012) and np.max(abs(change)) <= .003)
            self.quiet_steps = self.quiet_steps + 1 if settled else 0
            if self.quiet_steps < 3:
                return False
            self.start = tick
        return tick-self.start < 120 and np.max(abs(change[side])) <= .003


class PlantedRestartReadiness(OrdinalStairEntryReadiness):
    def __init__(self, count, camera):
        super().__init__(count, camera)
        self.recheck = [PlantedToeRestart() for _ in range(count)]

    def _decision(self, i, tick, request, gravity, angular, feet):
        command = super()._decision(i, tick, request, gravity, angular, feet)
        detail = self.last[i]
        target = self.tread[i]
        if (detail['reason'] != 'low_toe_at_lip' or target is None or target.rise <= 0
                or tick-target.last_observed_tick > self.max_target_age_ticks):
            return command
        basis = _level_basis(-gravity)
        toe = (feet[:, :3] + _rotate(feet[:, 3:], np.array([.145, 0., -.028]))) @ basis
        heel = (feet[:, :3] + _rotate(feet[:, 3:], np.array([-.050, 0., -.035]))) @ basis
        gaps = (target.front - toe[:, 0] + target.slope*toe[:, 1]) / np.hypot(1., target.slope)
        heights = np.minimum(toe[:, 2]-.005, heel[:, 2]) - (target.target_z - target.rise)
        if self.recheck[i].allow(tick, self.swing[i], gaps, heights):
            command[0] = min(request[0], .18)
            detail.update(reason='planted_toe_restart', forward_vx_m_s=float(command[0]))
        return command
