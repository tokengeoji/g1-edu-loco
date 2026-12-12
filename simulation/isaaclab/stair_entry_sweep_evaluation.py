# Author: Codex (IIC)
"""Frozen-model experiment for imminent low toe crossings during the first ascent step."""
from collections import deque

import numpy as np

from simulation.isaaclab.stair_command import ASCENT_SWEEP_EVAL
from simulation.isaaclab.stair_entry_readiness import _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_random_command import EpisodeCommands, RANDOM, relative_ankle_poses


class FirstLipSweep:
    """Compare both sphere trajectories to the recently registered first lip."""
    horizon_s = .12
    max_distance_m = .16
    min_closing_speed_m_s = .18
    min_clearance_m = .013
    max_optical_age_ticks = 50

    def __init__(self):
        self.samples = deque(maxlen=3)
        self.previous_flags = np.zeros(2, dtype=bool)

    def clear(self):
        self.samples.clear()
        self.previous_flags[:] = False

    def observe(self, tick, slope, front, height, rise, feet, gravity, source_tick):
        if (not 0 <= tick - source_tick <= self.max_optical_age_ticks
                or not np.isfinite([slope, front, height, rise]).all() or rise <= 0
                or not np.isfinite(gravity).all() or -gravity[2] < .94
                or feet.shape != (2, 7) or not np.isfinite(feet).all()):
            self.clear()
            return self.previous_flags.copy()

        # The 5 mm toe sphere and opposite rear sole landmarks are expressed in ankle frames.
        basis = _level_basis(-gravity)
        toe = (feet[:, :3] + _rotate(feet[:, 3:], np.array([.140, 0., -.028]))) @ basis
        heel = (feet[:, :3] + _rotate(feet[:, 3:], np.array([-.050, 0., -.030]))) @ basis
        normal_length = np.hypot(1., slope)
        toe_forward = (toe[:, 0] - slope * toe[:, 1]) / normal_length + .005
        heel_forward = (heel[:, 0] - slope * heel[:, 1]) / normal_length
        forward = toe_forward - front / normal_length
        clearance = toe[:, 2] - .005 - height
        separation = toe_forward - heel_forward[::-1]

        if self.samples and tick != self.samples[-1][0] + 10:
            self.clear()
        self.samples.append((tick, forward, clearance, separation))
        if len(self.samples) < 3:
            return self.previous_flags.copy()
        _, old_x, old_z, old_separation = self.samples[0]
        middle_x = self.samples[1][1]
        speed = (forward - middle_x) / .020
        old_speed = (middle_x - old_x) / .020
        acceleration = np.minimum(0., (speed - old_speed) / .020)
        swing = (separation - old_separation) / .040
        closing = (forward - old_x) / .040
        vertical = (clearance - old_z) / .040
        distance = -forward
        speed_sq_at_lip = speed**2 + 2 * acceleration * distance
        crossing_s = np.full(2, np.inf)
        moving = ((distance > 0.) & (distance < self.max_distance_m)
                  & (speed >= self.min_closing_speed_m_s) & (closing >= self.min_closing_speed_m_s)
                  & (swing >= self.min_closing_speed_m_s) & (speed_sq_at_lip > 0.))
        crossing_s[moving] = 2 * distance[moving] / (speed[moving] + np.sqrt(speed_sq_at_lip[moving]))
        # An advancing swing may settle onto the departure platform before reaching the lip.
        predicted_z = np.full(2, np.inf)
        predicted_z[moving] = clearance[moving] + vertical[moving] * crossing_s[moving]
        flat_landing = (vertical < 0.) & (predicted_z + rise <= .005)
        flags = (moving & (crossing_s <= self.horizon_s) & (predicted_z < self.min_clearance_m)
                 & (clearance < self.min_clearance_m) & ~flat_landing)
        confirmed = self.previous_flags & flags
        self.previous_flags = flags
        return confirmed


class SweepEntryReadiness(OrdinalStairEntryReadiness):
    """Add a forward veto after two consecutive warnings on the same approaching foot."""
    def __init__(self, count, camera):
        super().__init__(count, camera)
        self.sweep = [FirstLipSweep() for _ in range(count)]

    def _decision(self, i, tick, request, gravity, angular, feet):
        command = super()._decision(i, tick, request, gravity, angular, feet)
        detail = self.last[i]
        target = self.tread[i]
        monitor = self.sweep[i]
        if (self.phase[i] != "step" or target is None or target.rise <= 0
                or "target_last_optical_tick" not in detail or not self.valid_frame[i]
                or tick-self.frame_tick > 25 or not np.isfinite(angular).all()):
            monitor.clear()
            return command
        warnings = monitor.observe(tick, target.slope, target.front, target.target_z, target.rise,
                                   feet, gravity, target.last_observed_tick)
        if command[0] > 0 and warnings.any():
            command[0] = 0.
            side = "left" if warnings[0] else "right"
            detail.update(reason=f"sweeping_{side}_toe_at_lip", forward_vx_m_s=0.)
        return command


class FrozenSweepCommands(EpisodeCommands):
    """An evaluation-only source. The PPO curriculum loader never accepts this mode."""
    def __init__(self, count, camera, spec):
        if spec.get("mode") != ASCENT_SWEEP_EVAL:
            raise ValueError("Invalid sweep evaluation mode")
        super().__init__(count, camera, {**spec, "mode": RANDOM})
        self.gate = SweepEntryReadiness(count, camera)
        self.spec = dict(spec)

    def capture(self, tick, axial, state, active):
        self.gate.active_indices = np.flatnonzero(active)
        self.gate.capture(tick, axial.detach().cpu().numpy(), state["torso_pose"][:, 3:].detach().cpu().numpy(),
                          relative_ankle_poses(state))
