"""Frozen ascent ablation that selects the observed lifting foot for one toe-guard decision."""
from collections import deque

import numpy as np

from simulation.isaaclab.stair_command import BILATERAL_OWNER_EVAL as MODE
from simulation.isaaclab.stair_entry_readiness import _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_entry_swing_foot import _POINTS, _RADIUS


def select_guard_owner(samples, prior_owner, original_toe_offsets):
    """Use three consecutive observations of one settled sole and an advancing, rising opposite sole."""
    if len(samples) != 3 or prior_owner not in (0, 1):
        return None
    tick = samples[-1][0]
    if [sample[0] for sample in samples] != [tick - 20, tick - 10, tick]:
        return None
    positions = np.stack([sample[1] for sample in samples])
    if positions.shape != (3, 2, 2) or not np.isfinite(positions).all() or not np.isfinite(original_toe_offsets).all():
        return None

    stance = prior_owner
    swing = 1 - stance
    stance_offset, stance_height = positions[:, stance].T
    swing_offset, swing_height = positions[:, swing].T
    # Both the bounded optical target and the original v1 anchor must agree on distance to the lip.
    enough_room = (stance_offset[-1] <= -.035 and -.195 < swing_offset[-1] <= -.105
                   and original_toe_offsets[stance] <= -.035 and -.195 < original_toe_offsets[swing] <= -.105)
    supported = (np.max(abs(stance_height)) <= .012 and np.ptp(stance_height) <= .004
                 and np.ptp(stance_offset) <= .010)
    vertical = swing_height - stance_height
    forward = swing_offset - stance_offset
    lifting = (swing_height[-1] >= .018 and vertical[-1] >= .018 and vertical[-1] - vertical[0] >= .006
               and forward[-1] - forward[0] >= .006 and np.all(np.diff(forward) > 0))
    # Cover the full 20 ms command, using tracked optical travel and relative FK. Positive
    # changes in recent advance add an acceleration allowance, on top of the 35 mm margin.
    advances = np.maximum(np.maximum(np.diff(swing_offset), np.diff(forward)), 0.)
    next_advance = advances.max() + max(0., advances[-1] - advances[-2])
    projected = max(swing_offset[-1], original_toe_offsets[swing]) + next_advance + .035
    return swing if enough_room and supported and lifting and projected <= -.085 else None


class BilateralToeGuard(OrdinalStairEntryReadiness):
    def __init__(self, count, camera):
        super().__init__(count, camera)
        self.guard_history = [deque(maxlen=3) for _ in range(count)]

    def _decision(self, i, tick, request, gravity, angular, feet):
        issued = super()._decision(i, tick, request, gravity, angular, feet)
        detail = self.last[i]
        detail.update(source_toe_guard=-1 if self.swing[i] is None else self.swing[i], bilateral_guard_owner=-1)
        target = self.tread[i]
        history = self.guard_history[i]
        if (self.phase[i] != "step" or target is None or target.rise <= 0 or self.anchor[i] is None
                or self.anchor[i][2] <= 0 or request[0] <= 0 or not self.valid_frame[i]
                or self.edge[i] is None or target.last_observed_tick != self.frame_tick
                or not 0 <= tick - self.frame_tick <= 25 or not 0 <= tick - target.last_observed_tick <= self.max_target_age_ticks
                or not np.isfinite(gravity).all() or -gravity[2] < .94
                or not np.isfinite(angular).all() or np.linalg.norm(angular[:2]) >= 1.7
                or feet.shape != (2, 7) or not np.isfinite(feet).all()):
            history.clear()
            return issued

        basis = _level_basis(-gravity)
        points = (feet[:, None, :3] + _rotate(feet[:, None, 3:], _POINTS)) @ basis
        distance = (points[:, :, 0] - target.slope * points[:, :, 1] - target.front) / np.hypot(1., target.slope)
        offset = np.max(distance + _RADIUS, axis=1)
        height = np.min(points[:, :, 2] - _RADIUS, axis=1) - (target.target_z - target.rise)
        history.append((tick, np.stack((offset, height), axis=1)))
        if detail["reason"] != "low_toe_at_lip" or self.swing[i] is None:
            return issued

        toe = (feet[:, :3] + _rotate(feet[:, 3:], np.array([.145, 0., -.028]))) @ basis
        anchor = self.anchor[i]
        original_toe_offsets = toe[:, 0] - anchor[3] * toe[:, 1] - anchor[0]
        side = select_guard_owner(history, self.swing[i], original_toe_offsets)
        if side is not None:
            # The original v1 toe guard passes the request from -19.5 to -10.5 cm, away
            # from the low-toe, touchdown, transfer and unlatching bands. All subsequent
            # v2/v3 checks have already run and must still leave a pure low-toe hold.
            issued[0] = request[0]
            detail.update(reason="observed_bilateral_swing_behind_lip", bilateral_guard_owner=side,
                          forward_vx_m_s=float(issued[0]))
        return issued
