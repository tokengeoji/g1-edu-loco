"""Sensor-bounded first-step recovery and common operator waypoints."""
import numpy as np

from simulation.isaaclab.stair_entry_descent_map_probe import OpticalMapProbe
from simulation.isaaclab.stair_entry_readiness import _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness


# Both holds are operator instructions in metres from the visually acquired first
# lip. Every lane gets both; an intermediate hold also fits the upper platform.
WAYPOINTS = (1.40, 3.75)
DWELL_TICKS = 1250
MAX_RETREAT_M = .07


class FootOdometry:
    """Planar stance odometry from local sole FK, gravity and gyro at 50 Hz."""
    def __init__(self):
        self.distance = 0.
        self.yaw = 0.
        self.previous = None

    def update(self, feet, gravity, angular, *, reversing=False):
        if (feet.shape != (2, 7) or not np.isfinite(feet).all()
                or not np.isfinite(gravity).all() or not np.isfinite(angular).all() or -gravity[2] < .90):
            self.previous = None
            return False
        basis = _level_basis(-gravity)
        self.yaw += float(angular @ (-gravity)) * .02
        # The forward axis stays aligned to the initial body heading during turns.
        axis = np.array([np.cos(self.yaw), -np.sin(self.yaw), 0.])
        toe = (feet[:, :3] + _rotate(feet[:, 3:], np.array([.145, 0., -.028]))) @ basis
        heel = (feet[:, :3] + _rotate(feet[:, 3:], np.array([-.050, 0., -.035]))) @ basis
        marks = np.stack([toe @ axis, heel @ axis], axis=1)
        if self.previous is not None:
            lower = (heel[:, 2] < toe[:, 2]).astype(int)
            # Use the same material landmark at both ends of the interval. The
            # rearward-moving sole usually belongs to stance during forward gait.
            forward = (self.previous - marks)[np.arange(2), lower]
            step = np.min(forward) if reversing else np.max(forward)
            self.distance += float(np.clip(step, -.03, .03))
        self.previous = marks
        return True


def apply_waypoint(state, gate, i, tick, fresh, command):
    """Brake or hold a shared operator waypoint after a completed visual transfer."""
    odom = state.odometry[i]
    reason = None
    index = state.waypoint[i]
    remaining = state.origin[i] + WAYPOINTS[index] - odom.distance
    if remaining <= 0. or state.dwell_start[i] is not None:
        if state.dwell_start[i] is None:
            state.dwell_start[i] = tick
        command[:] = 0.
        reason = "operator_waypoint_hold"
        # A common inspection stop becomes a final hold on a landing.
        # Only a measured descending tread with two bounded lips can
        # reopen travel from the first stop, never a single platform drop.
        if state.continuation_frame_tick[i] != gate.frame_tick:
            state.continuation_frame_tick[i] = gate.frame_tick
            edge = gate.edge[i] if fresh else None
            bounded = (edge is not None and edge.rise < -.032 and .25 <= edge.x <= 1.4
                       and gate.tread_depth[i] is not None)
            state.continuation_frames[i] = state.continuation_frames[i]+1 if bounded else 0
        if (index == 0 and tick-state.dwell_start[i] >= DWELL_TICKS and fresh
                and state.continuation_frames[i] >= 3):
            state.waypoint[i] += 1
            state.dwell_start[i] = None
    elif fresh and command[0] > 0 and remaining < .25:
        command[0] = min(command[0], max(.15, remaining * 1.5))
        reason = "operator_waypoint_braking"
    return reason


class WaypointEntryReadiness(OrdinalStairEntryReadiness):
    max_target_age_ticks = 300

    def __init__(self, count, camera, *, recover_to_view=False):
        super().__init__(count, camera)
        self.recover_to_view = recover_to_view
        self.retreat_odometry = np.zeros(count)
        self.odometry = [FootOdometry() for _ in range(count)]
        self.origin = np.full(count, np.nan)
        self.waypoint = np.zeros(count, int)
        self.dwell_start = [None] * count
        self.continuation_frames = np.zeros(count, int)
        self.continuation_frame_tick = np.full(count, -1, int)
        self.block_start = [None] * count
        self.retreat_start = [None] * count
        self.retry_count = np.zeros(count, int)
        self.aborted = np.zeros(count, bool)
        self.reverse_commanded = np.zeros(count, bool)

    def _clear_entry(self, i):
        self.phase[i] = "align"
        self.swing[i] = self.tread[i] = self.anchor[i] = None
        self.prior_heel[i] = self.prior_toe[i] = None
        self.crossed[i] = False
        self.stable[i] = self.touchdown[i] = 0
        self.landing[i] = 0
        self.optical[i] = OpticalMapProbe()
        self.block_start[i] = self.retreat_start[i] = None

    def _decision(self, i, tick, request, gravity, angular, feet):
        odom = self.odometry[i]
        local = odom.update(feet, gravity, angular, reversing=self.reverse_commanded[i])
        self.reverse_commanded[i] = False
        fresh = local and self.valid_frame[i] and 0 <= tick-self.frame_tick <= 25
        before = self.phase[i]
        observed = self.edge[i]
        original_lip = (observed is not None and np.isfinite(self.origin[i])
                        and abs(odom.distance + observed.x*np.cos(odom.yaw) - self.origin[i]) <= .065)
        # Equal stair heights repeat. Keep the measured identity when returning
        # to alignment, including when the next lip is the first visible edge.
        if before == "align" and self.retry_count[i] and not original_lip:
            self.edge[i] = None
        command = super()._decision(i, tick, request, gravity, angular, feet)
        self.edge[i] = observed
        detail = self.last[i]
        if before in ("align", "approach") and self.phase[i] == "step" and not np.isfinite(self.origin[i]):
            # Only the first measured lip can anchor this externally supplied route.
            self.origin[i] = odom.distance + self.tread[i].front * np.cos(odom.yaw)
        target = self.tread[i]
        if self.aborted[i]:
            command[:] = 0.
            detail.update(reason="entry_reacquisition_failed", forward_vx_m_s=0.)
            return command
        if self.retreat_start[i] is not None:
            # Reverse is allowed only while the soles are still on the measured
            # departure side; stop immediately when the original lip is visible
            # again with enough space to plan a new first swing.
            start_tick, start_front = self.retreat_start[i]
            edge = self.edge[i] if fresh else None
            reacquired = (original_lip and edge is not None and self.tread_depth[i] is not None and start_front+.04 <= edge.x <= .60
                          and target is not None and abs(edge.rise-target.rise) < .025)
            command[:] = 0.
            if reacquired:
                self._clear_entry(i)
                detail.update(phase="align", reason="reacquired_entry")
            elif self._retreat_limit(i, tick, fresh, target):
                self._clear_entry(i)
                detail.update(phase="align", reason="retry_visual_alignment")
            elif self._on_departure(i, target, feet, gravity) and request[0] > 0:
                command[0] = -.10
                self.reverse_commanded[i] = True
                detail["reason"] = "retreat_on_departure"
            detail["forward_vx_m_s"] = float(command[0])
            return command
        # The inherited gate selects the foremost foot. A grounded toe is often
        # the support foot, so it must not remain latched as the swing candidate.
        if detail["reason"] == "low_toe_at_lip" and fresh and target is not None:
            toe = (feet[:, :3] + _rotate(feet[:, 3:], np.array([.145, 0., -.028]))) @ _level_basis(-gravity)
            side = self.swing[i]
            if side is not None and abs(toe[side, 2] - (target.target_z-target.rise)) <= .018:
                other = 1-side
                # Require observed opposite-foot liftoff and a localized, bounded
                # target before resuming a slow forward request.
                if (toe[other, 2]-toe[side, 2] > .025 and tick-target.last_observed_tick <= self.max_target_age_ticks
                        and toe[other, 0]-target.slope*toe[other, 1] < target.front-.03):
                    self.swing[i] = other
                    command[0] = min(request[0], .20)
                    detail.update(reason="observed_opposite_liftoff", swing_foot=other)
        blocked = request[0] > 0 and abs(command[0]) < 1.e-7 and self.phase[i] in ("step", "align")
        if blocked:
            if self.block_start[i] is None:
                self.block_start[i] = tick
            wait = tick-self.block_start[i]
            if wait >= 125 and self.retry_count[i] < 2 and fresh and target is not None and self._on_departure(i, target, feet, gravity):
                self.retreat_start[i] = (tick, target.front)
                self.retreat_odometry[i] = odom.distance
                self.retry_count[i] += 1
                detail["reason"] = "prepare_departure_retreat"
            elif wait >= 750:
                self.aborted[i] = True
                command[:] = 0.
                detail["reason"] = "entry_reacquisition_failed"
        else:
            self.block_start[i] = None
        if self.phase[i] == "traverse" and np.isfinite(self.origin[i]):
            reason = apply_waypoint(self, self, i, tick, fresh, command)
            if reason is not None:
                detail["reason"] = reason
        detail["forward_vx_m_s"] = float(command[0])
        return command

    def _retreat_limit(self, i, tick, fresh, target):
        if not fresh or target is None:
            return True
        start_tick, start_front = self.retreat_start[i]
        if not self.recover_to_view:
            return tick-start_tick >= 350 or target.front-start_front >= MAX_RETREAT_M
        # Three archived v4 lanes spent their entire 7 cm budget with the first
        # lip still in the camera's near blind region. Back only far enough for
        # the original near lip and its return to view, plus a discrete-step margin.
        # Limit travel with both sole odometry and target motion, independent of terrain truth.
        needed = np.clip(.34-start_front, MAX_RETREAT_M, .18)
        retreat = self.retreat_odometry[i] - self.odometry[i].distance
        return tick-start_tick >= 900 or max(retreat, target.front-start_front) >= needed

    def _on_departure(self, i, target, feet, gravity):
        if self.crossed[i].any():
            return False
        basis = _level_basis(-gravity)
        toe = (feet[:, :3]+_rotate(feet[:, 3:], np.array([.145, 0., -.028]))) @ basis
        heel = (feet[:, :3]+_rotate(feet[:, 3:], np.array([-.050, 0., -.035]))) @ basis
        level = np.minimum(toe[:, 2]-.005, heel[:, 2])
        return bool((toe[:, 0]-target.slope*toe[:, 1] < target.front+.012).all()
                    and (abs(level-(target.target_z-target.rise)) < .023).all())
