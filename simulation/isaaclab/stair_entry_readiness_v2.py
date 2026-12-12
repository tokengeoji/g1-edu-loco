# Author: Codex (IIC)
"""Keep the first target's measured front, back and height through the first foot transfer."""
from dataclasses import dataclass

import numpy as np

from simulation.isaaclab.stair_entry_readiness import StairEntryReadiness, _level_basis, _rotate


def measured_depth_of_tread(stereo, axial, quat, edge):
    """Bracket the rear lip with an observed target plane and the next distinct level."""
    up = _rotate(quat*[1., -1., -1., -1.], np.array([0., 0., 1.]))
    basis = _level_basis(up)
    origin = stereo.mount @ basis
    rays = stereo.rays @ basis
    valid = np.isfinite(axial[::-1]) & (axial[::-1] > .1)
    pts = origin + rays*np.where(valid, axial[::-1], np.nan)[..., None]
    x, y, z = pts.transpose(2, 0, 1)
    norm = np.hypot(1., edge.slope)
    longitudinal = (x - edge.slope*y - edge.x) / norm
    centered = abs(y + edge.slope*x) / norm < .40
    on_plane = valid & (abs(z-edge.target_z) < .011) & centered
    # At least one contiguous patch per ray column on the first horizontal tread.
    leaving = (on_plane[:-2] & on_plane[1:-1] & valid[2:] &
               (np.sign(edge.rise)*(z[2:]-edge.target_z) > .018) &
               (longitudinal[1:-1] > .10) & (longitudinal[1:-1] < .55))
    have = leaving.any(axis=0)
    if have.sum() < 7:
        return None
    j = np.arange(64)[have]
    r = leaving[:, have].argmax(axis=0)+2
    outer = longitudinal[r, j]
    if edge.rise < 0:
        # On a descending stair the lower-tread reflection lies beyond the occluded lip.
        ray = rays[r, j]
        continued = origin + ((edge.target_z-origin[2])/ray[:, 2])[:, None]*ray
        outer = (continued[:, 0] - edge.slope*continued[:, 1] - edge.x)/norm
    estimates = .5*(longitudinal[r-1, j]+outer)
    depth = np.median(estimates)
    inliers = abs(estimates-depth) < .035
    if np.count_nonzero(inliers) < 7 or np.ptp(y[r-1, j][inliers]) < .23:
        return None
    return float(np.median(estimates[inliers])) if .14 < depth < .55 else None


@dataclass
class FirstTread:
    front: float
    back: float
    target_z: float
    rise: float
    slope: float
    last_observed_tick: int
    center: float
    center_tick: int
    heading: float


class BoundedStairEntryReadiness(StairEntryReadiness):
    """Causal visual/kinematic transfer estimate. True training success remains independently force-scored."""
    max_target_age_ticks = 65

    def __init__(self, count, camera):
        super().__init__(count, camera)
        self.tread_depth = [None] * count
        self.tread = [None] * count
        self.crossed = np.zeros((count, 2), dtype=bool)
        self.prior_heel = [None] * count
        self.prior_toe = [None] * count
        self.landing = np.zeros((count, 2), dtype=int)
        self.already_scored_frame = np.full(count, -1, dtype=int)

    def capture(self, tick, axial_numpy, torso_quaternion_wxyz_numpy):
        if tick == self.frame_tick:
            return
        super().capture(tick, axial_numpy, torso_quaternion_wxyz_numpy)
        for i in self.active_indices:
            e = self.edge[i]
            self.tread_depth[i] = None if e is None else measured_depth_of_tread(
                self.stereo, axial_numpy[i], torso_quaternion_wxyz_numpy[i], e)

    def _decision(self, i, tick, request, gravity, angular, feet):
        previous_phase = self.phase[i]
        candidate = self.edge[i]
        # Disallow first-step release until both longitudinal boundaries are measured.
        if (previous_phase != "step" and previous_phase != "traverse" and candidate is not None
                and candidate.x <= .60 and self.tread_depth[i] is None):
            self.phase[i] = "align"
            self.edge[i] = None
        out = super()._decision(i, tick, request, gravity, angular, feet)
        self.edge[i] = candidate
        detail = self.last[i]
        if previous_phase in ("approach", "align") and self.phase[i] == "step":
            span = self.tread_depth[i] * np.hypot(1., candidate.slope)
            self.tread[i] = FirstTread(candidate.x, candidate.x+span, candidate.target_z,
                                       candidate.rise, candidate.slope, self.frame_tick, candidate.center, self.frame_tick,
                                       float(-np.arctan(candidate.slope)))
        if previous_phase != "step":
            return out
        # The v1 single-landmark state may have provisionally passed. Only the
        # following bounded two-foot test may complete the v2 transfer.
        self.phase[i] = "step"
        self.touchdown[i] = 0
        if feet.shape != (2, 7) or not np.isfinite(feet).all() or -gravity[2] < .94:
            self.landing[i] = 0
            out[:] = 0.
            detail.update(phase="step", reason="unavailable_sole_pose", forward_vx_m_s=0.)
            return out
        basis = _level_basis(-gravity)
        toe = (feet[:, :3]+_rotate(feet[:, 3:], np.array([.145, 0., -.028]))) @ basis
        heel = (feet[:, :3]+_rotate(feet[:, 3:], np.array([-.050, 0., -.035]))) @ basis
        target = self.tread[i]
        prev_toe, prev_heel = self.prior_toe[i], self.prior_heel[i]
        self.prior_toe[i], self.prior_heel[i] = toe, heel
        if prev_toe is None:
            detail.update(phase="step", reason="initialize_bounded_track")
            return out
        d_heel = heel-prev_heel
        d_toe = toe-prev_toe
        # During heel-off the toe is planted and the heel moves even in a stable
        # stance. Compare motion at each sole's lower contact landmark.
        d_sole = np.where((toe[:, 2]-.005 < heel[:, 2])[:, None], d_toe, d_heel)
        # Horizontal odometry matches the original front OR its original rear
        # boundary. Reobserving the next lip may not change the target's identity.
        stance = int(np.argmin(d_heel[:, 0]))
        travel = d_heel[stance, 0] - target.slope*d_heel[stance, 1]
        target.heading -= float(angular @ (-gravity)) * .020
        target.center += np.clip(d_heel[stance, 1], -.018, .018)
        target.front += np.clip(travel, -.025, .025)
        target.back += np.clip(travel, -.025, .025)
        target.target_z += np.clip(d_heel[stance, 2], -.018, .018)
        if candidate is not None and self.already_scored_frame[i] != self.frame_tick:
            self.already_scored_frame[i] = self.frame_tick
            near_residual, far_residual = candidate.x-target.front, candidate.x-target.back
            # The same direction of travel and optical height agree for either lip.
            if abs(candidate.rise-target.rise) < .024:
                if abs(near_residual) < .07 and abs(candidate.target_z-target.target_z) < .025:
                    height, correction = candidate.target_z, near_residual
                elif abs(far_residual) < .07 and abs(candidate.target_z-candidate.rise-target.target_z) < .025:
                    height, correction = candidate.target_z-candidate.rise, far_residual
                else:
                    height = None
                if height is not None:
                    target.front += correction
                    target.back += correction
                    target.target_z = height
                    target.last_observed_tick = self.frame_tick
                    target.heading = float(-np.arctan(candidate.slope))
                    if candidate.center is not None:
                        target.center = candidate.center
                        target.center_tick = self.frame_tick

        lead = toe[:, 0] - target.slope*toe[:, 1]
        rear = heel[:, 0] - target.slope*heel[:, 1]
        midpoint = (lead+rear)/2
        z = np.minimum(toe[:, 2]-.005, heel[:, 2])
        self.crossed[i] |= ((lead >= target.front)
                            & (lead < target.back-.015) & (z > target.target_z-.025))
        recent = (tick-target.last_observed_tick <= self.max_target_age_ticks and tick-self.frame_tick <= 25
                  and self.valid_frame[i] and request[0] > 0 and np.linalg.norm(angular[:2]) < 1.7)
        qualifying = np.zeros(2, dtype=bool)
        checks = []
        for side in (0, 1):
            opposite = 1-side
            # Keep the opposite heel on the measured departure level. A candidate
            # settled next to a foot already on the second tread cannot satisfy this.
            opposite_on_departure = (rear[opposite] < target.front+.025 and
                                     abs(z[opposite] - (target.target_z-target.rise)) < .020)
            measured_height = z[side]-z[opposite]
            relative = d_sole[side]-d_sole[opposite]
            stable = abs(relative[2]) < .006 and np.linalg.norm(relative[:2]) < .010
            inside = (midpoint[side] > target.front+.025 and midpoint[side] < target.back-.025
                      and lead[side] < target.back+.015)
            qualifying[side] = (recent and self.crossed[i, side] and inside and stable and opposite_on_departure
                                and abs(measured_height-target.rise) < .019 and abs(z[side]-target.target_z) < .015)
            checks.append(dict(side=side, recent=bool(recent), crossed=bool(self.crossed[i, side]), inside=bool(inside),
                               stationary=bool(stable), departure_foot=bool(opposite_on_departure),
                               height_error_m=float(measured_height-target.rise), surface_gap_m=float(z[side]-target.target_z),
                               relative_motion_m=relative.tolist()))
            self.landing[i, side] = self.landing[i, side]+1 if qualifying[side] else 0
        # Continue closed-loop steering after the entry decision. Gyro carries the
        # last observed heading briefly. Lateral corrections expire independently.
        steering = (request[0] > 0 and tick-self.frame_tick <= 25 and self.valid_frame[i]
                    and np.linalg.norm(angular[:2]) < 1.7)
        if steering:
            if tick-target.last_observed_tick <= 90:
                out[2] = np.clip(1.25*target.heading, -.24, .24)
            if tick-target.center_tick <= 65:
                out[1] = np.clip(1.25*target.center, -.14, .14)
            if not self.crossed[i].any() and (abs(target.heading) > .15 or abs(target.center) > .115):
                out[0] = 0.
                detail["reason"] = "realign_before_crossing"
        good = np.flatnonzero(self.landing[i] >= 3)
        if good.size:
            foot = int(good[0])
            self.swing[i] = foot
            self.phase[i] = "traverse"
            detail.update(phase="traverse", reason="bounded_first_support_proxy", swing_foot=foot,
                          toe_clearance_m=float(toe[foot, 2]-target.target_z))
        elif not recent and request[0] > 0:
            out[0] = 0.
            detail.update(phase="step", reason="first_tread_localization_lost")
        elif (midpoint >= target.back).any() and request[0] > 0:
            out[0] = 0.
            detail.update(phase="step", reason="past_first_tread_without_support")
        else:
            detail["phase"] = "step"
        detail.update(forward_vx_m_s=float(out[0]), first_tread_back_m=target.back,
                      first_tread_front_m=target.front, target_last_optical_tick=int(target.last_observed_tick),
                      first_tread_target_z_m=float(target.target_z), landing_checks=checks)
        return out
