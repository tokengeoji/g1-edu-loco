# Author: Codex (IIC)
"""First-step velocity requests from raw stereo, IMU and robot-local foot kinematics."""
from dataclasses import dataclass
import numpy as np


def _rotate(q, v):
    twice = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * twice + np.cross(q[..., 1:], twice)


def _level_basis(up):
    """Heading and gravity compensated axes in torso coordinates, without a world yaw."""
    up = up / np.linalg.norm(up)
    front = np.array([1., 0., 0.]) - up[0] * up
    front /= np.linalg.norm(front)
    return np.stack((front, np.cross(up, front), up), axis=1)


@dataclass(frozen=True)
class Edge:
    x: float
    slope: float
    center: float | None
    rise: float
    target_z: float


class StereoEntry:
    def __init__(self, camera):
        pattern = camera["pattern_cfg"]
        h, w = pattern["height"], pattern["width"]
        if (h, w) != (36, 64):
            raise ValueError("Expected uncropped 64 by 36 axial depth")
        row, col = np.indices((h, w))
        f = pattern["focal_length"]
        rays = np.stack((np.ones_like(col), (.5-(col+.5)/w)*pattern["horizontal_aperture"]/f,
                         (.5-(row+.5)/h)*pattern["vertical_aperture"]/f), axis=2)
        mount = camera["offset"]
        q = np.asarray(mount["rot"], float)
        self.rays = _rotate(q / np.linalg.norm(q), rays)[::-1]
        self.mount = np.asarray(mount["pos"], float)

    def observe(self, axial, quat):
        # Neither absolute position nor magnetic/world heading is needed.
        if not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat), 1., atol=.001):
            return None, False
        up = _rotate(quat * [1., -1., -1., -1.], np.array([0., 0., 1.]))
        if up[2] < .6:
            return None, False
        basis = _level_basis(up)
        rays, origin = self.rays @ basis, self.mount @ basis
        d = axial[::-1]
        good = np.isfinite(d) & (d > .1)
        points = np.where(good, d, np.nan)[..., None] * rays + origin
        x, y, z = points.transpose(2, 0, 1)
        floor = z[:4, 24:40]
        if np.isfinite(floor).sum() < 34:
            return None, False
        base = np.median(floor[np.isfinite(floor)])
        on_base = good & (abs(z-base) < .014)
        # Flat measured points across a corridor. Gaps/occlusion don't grant approach.
        clear_flat = all((on_base & (abs(y) <= .20) & (x >= a) & (x < a+.13)).sum() >= 6
                         for a in (.41, .53, .65, .77))
        # Locate the first departure from a continuous support surface for each ray column.
        departures = (~on_base[1:] & good[1:] & on_base[:-1]
                      & (abs(z[1:]-base) >= .015) & (x[:-1] >= .15) & (x[:-1] <= 1.7))
        have = departures.any(axis=0)
        col = np.arange(64)
        start = departures.argmax(axis=0) + 1
        # Pixel at which the new horizontal tread first persists over two rows.
        rows = np.arange(35)[:, None]
        plateau = (good[:-1] & good[1:] & (abs(z[1:]-z[:-1]) < .011)
                   & (abs(z[:-1]-base) >= .032) & (rows >= start) & (rows < start+9))
        have &= plateau.any(axis=0)
        r = plateau.argmax(axis=0)
        new_z = (z[r, col] + z[r+1, col])*.5
        sign = np.sign(new_z-base)
        center = have & (abs(y[start-1, col]) < .45)
        if center.sum() < 10:
            return None, clear_flat
        sign_mode = np.sign(sign[center].sum())
        center &= sign == sign_mode
        if center.sum() < 9:
            return None, clear_flat
        target = np.median(new_z[center])
        center &= abs(new_z-target) < .019
        if center.sum() < 8:
            return None, clear_flat
        # The lip is bracketed by adjacent view rays on the approach plane on descent;
        # the back of the observable gap is the lower tread, displaced from the lip.
        t_base = (base-origin[2])/rays[start, col, 2]
        outer_x = np.where(sign_mode < 0, origin[0] + t_base*rays[start, col, 0], x[start, col])
        outer_y = np.where(sign_mode < 0, origin[1] + t_base*rays[start, col, 1], y[start, col])
        ex = (x[start-1, col]+outer_x)*.5
        ey = (y[start-1, col]+outer_y)*.5
        if np.ptp(ey[center]) < .32:
            return None, clear_flat
        slope, edge = np.polyfit(ey[center], ex[center], 1)
        keep = center & (abs(ex-edge-ey*slope) < .045)
        if keep.sum() < 8 or np.ptp(ey[keep]) < .30:
            return None, clear_flat
        slope, edge = np.polyfit(ey[keep], ex[keep], 1)
        if abs(slope) > .85:
            return None, clear_flat
        # Project ray intersections onto the observed first target plane. Use interior
        # and exterior measurements on BOTH sides; a cropped edge is unknown.
        with np.errstate(divide="ignore", invalid="ignore"):
            projected = origin + ((target-origin[2])/rays[:, :, 2])[..., None]*rays
        px, py, _ = projected.transpose(2, 0, 1)
        norm = np.hypot(1., slope)
        ahead = (px - slope*py-edge)/norm
        lateral = (py + slope*px)/norm
        strip = good & (ahead > .015) & (ahead < .18)
        inside = strip & (abs(z-target) < .014)
        outside = strip & (abs(z-target) > .030)
        center_offset = None
        if inside.sum() >= 16:
            low, high = np.min(lateral[inside]), np.max(lateral[inside])
            # Bracket both edges with valid range observations. Median edge points
            # within each extreme band limit sensitivity to a grazing corner.
            if ((lateral[outside] < low-.015).any() and (lateral[outside] > high+.015).any()
                    and high-low > .36):
                center_offset = float((low+high)/2)
        return Edge(float(edge), float(slope), center_offset, float(target-base), float(target)), clear_flat


class StairEntryReadiness:
    """A command supervisor. Stable feet are kinematic proxies, independent of strict contact scoring."""
    def __init__(self, count, camera):
        self.stereo = StereoEntry(camera)
        self.count = count
        self.active_indices = range(count)
        self.frame_tick = -1000
        self.edge = [None] * count
        self.flat = [False] * count
        self.valid_frame = np.zeros(count, dtype=bool)
        self.phase = ["approach"] * count
        self.anchor = [None] * count
        self.swing = [None] * count
        self.stable = np.zeros(count, dtype=int)
        self.touchdown = np.zeros(count, dtype=int)
        self.last = [{} for _ in range(count)]
        self.previous = [None] * count
        self.tick = None
        self.output = None

    def capture(self, tick, axial_numpy, torso_quaternion_wxyz_numpy):
        if tick < self.frame_tick:
            raise ValueError("Reset the readiness supervisor on episode reset")
        if tick == self.frame_tick:
            return
        d, q = np.asarray(axial_numpy), np.asarray(torso_quaternion_wxyz_numpy)
        if d.shape != (self.count, 36, 64) or q.shape != (self.count, 4):
            raise ValueError("One uncropped stereo exposure and torso IMU per lane required")
        self.frame_tick = tick
        self.valid_frame = (np.isfinite(d[:, 12:, 16:48]) & (d[:, 12:, 16:48] > .1)).sum(axis=(1, 2)) >= 48
        for i in self.active_indices:
            self.edge[i], self.flat[i] = self.stereo.observe(d[i], q[i])

    def command(self, tick, requested_command_numpy, gravity_body_numpy, angular_body_numpy, foot_relative_torso_numpy):
        if tick == self.tick:
            return self.output.copy()
        if self.tick is not None and tick != self.tick+10:
            raise ValueError("Readiness updates require consecutive 20 ms decisions")
        self.tick = tick
        request = np.asarray(requested_command_numpy, dtype=np.float32)
        gravity, angular, foot = map(np.asarray, (gravity_body_numpy, angular_body_numpy, foot_relative_torso_numpy))
        if (request.shape != (self.count, 3) or gravity.shape != request.shape or angular.shape != request.shape
                or foot.shape not in ((self.count, 2, 3), (self.count, 2, 7))):
            raise ValueError("Require lane-aligned commands, IMU and body-local foot poses")
        self.output = np.zeros_like(request)
        for i in self.active_indices:
            self.output[i] = self._decision(i, tick, request[i], gravity[i], angular[i], foot[i])
        return self.output.copy()

    def _decision(self, i, tick, request, gravity, angular, feet):
        e = self.edge[i] if tick-self.frame_tick <= 25 else None
        phase = self.phase[i]
        out = np.zeros(3)
        kin = np.isfinite(feet).all() and np.isfinite(gravity).all() and np.linalg.norm(gravity) > .8
        upright = kin and -gravity[2] > .94 and np.isfinite(angular).all() and np.linalg.norm(angular[:2]) < 1.7
        toe = heels = clearance = heel_clearance = None
        quiet = False
        if kin and -gravity[2] > .60:
            basis = _level_basis(-gravity)
            pos = feet[:, :3] @ basis
            if feet.shape[1] == 7:
                # Calibrated lower leading sole point in both G1 ankle-roll frames.
                toe = (feet[:, :3] + _rotate(feet[:, 3:], np.array([.145, 0., -.028]))) @ basis
                heels = np.stack([(feet[:, :3] + _rotate(feet[:, 3:], np.array([-.050, y, -.030]))) @ basis
                                  for y in (-.025, .025)], axis=1)
            if self.previous[i] is not None:
                motion = pos - self.previous[i]
                # One low foot with modest displacement relative to the torso, plus
                # small height separation. This is not a force or world-slip reading.
                lower = int(np.argmin(pos[:, 2]))
                quiet = (np.ptp(pos[:, 2]) < .060 and np.linalg.norm(motion[lower, :2]) < .013
                         and abs(motion[lower, 2]) < .006)
            else:
                motion = np.zeros_like(pos)
            self.previous[i] = pos
        else:
            self.previous[i] = None

        fresh = 0 <= tick-self.frame_tick <= 25
        reason = "operator_stop"
        if request[0] <= 0:
            self.stable[i] = 0
        elif not upright:
            self.stable[i] = 0
            reason = "posture"
        elif not fresh or not self.valid_frame[i]:
            self.stable[i] = 0
            reason = "stale_depth" if not fresh else "insufficient_depth"
        elif phase == "traverse":
            out[:] = request
            reason = "first_transfer_observed"
        elif phase == "step":
            # Anchor the first visible tread to the stance foot. This tracks it into
            # the near camera blind spot; a second edge must not replace the first.
            anchor = self.anchor[i]
            # A planted foot moves backwards in body coordinates as the torso advances.
            # Switch between stance feet rather than carrying the first flat-ground
            # swing foot all the way to the stair. Use actual tread measurements while visible.
            stance = int(np.argmin(motion[:, 0]))
            anchor[0] += np.clip(motion[stance, 0]-anchor[3]*motion[stance, 1], -.024, .024)
            anchor[1] += np.clip(motion[stance, 2], -.018, .018)
            if e is not None and abs(e.x-anchor[0]) < .09 and abs(e.rise-anchor[2]) < .035:
                anchor[:] = [e.x, e.target_z, e.rise, e.slope]
            out[:] = request
            reason = "waiting_for_liftoff"
            if toe is not None:
                lead = toe[:, 0] - anchor[3]*toe[:, 1] - anchor[0]
                candidate = int(np.argmax(lead))
                if self.swing[i] is None and lead[candidate] > -.18:
                    self.swing[i] = candidate
                swing = self.swing[i]
                if swing is not None:
                    ahead = lead[swing]
                    clearance = float(toe[swing, 2] - anchor[1])
                    reason = "swing_monitor"
                    if -.085 < ahead < .012 and clearance < .013 and anchor[2] > 0:
                        out[0] = 0.
                        reason = "low_toe_at_lip"
                    if anchor[2] < 0:
                        # Two 5 mm rear sole spheres on each ankle-roll link. Test
                        # the lower surface of each sphere as it crosses the upper lip.
                        heel = heels[swing]
                        heel_gap = heel[:, 0]-anchor[3]*heel[:, 1]-anchor[0]
                        heel_z = heel[:, 2]-.005-(anchor[1]-anchor[2])
                        heel_clearance = float(heel_z.min())
                        if ((abs(heel_gap) <= .05) & (heel_z < .012)).any():
                            out[0] = 0.
                            reason = "low_heel_at_departure_lip"
                    # Forefoot over the target, at its camera-estimated height, with
                    # limited vertical motion relative to the other foot.
                    at_tread = (ahead > .060 and abs(clearance) < .033
                                and abs(motion[swing, 2]-motion[1-swing, 2]) < .008
                                and abs(motion[swing, 0]-motion[1-swing, 0]) < .015)
                    self.touchdown[i] = self.touchdown[i]+1 if at_tread else 0
                    if ahead > .060 and abs(clearance) < .033:
                        out[0] = 0.
                        reason = "settle_first_foot"
                    if self.touchdown[i] >= 3:
                        phase = "traverse"
                    elif ahead < -.20:
                        # A foot can return to the approach without landing on the stair.
                        self.swing[i] = None
        else:
            if e is not None and e.x <= .60:
                phase = "align"
            if e is not None:
                angle = -np.arctan(e.slope)
                out[2] = np.clip(1.25*angle, -.24, .24)
                if e.center is not None:
                    out[1] = np.clip(1.25*e.center, -.14, .14)
                aligned = abs(angle) <= .13 and e.center is not None and abs(e.center) <= .10
                if phase == "align":
                    ready = aligned and quiet and .24 <= e.x <= .60
                    self.stable[i] = self.stable[i]+1 if ready else 0
                    reason = "align_or_settle"
                    if self.stable[i] >= 3:
                        phase = "step"
                        self.anchor[i] = [e.x, e.target_z, e.rise, e.slope]
                        out[:] = request
                        reason = "aligned_stance"
                else:
                    out[0] = request[0]
                    reason = "observed_approach"
            elif phase == "approach" and fresh and self.flat[i]:
                out[0] = min(request[0], .35)
                reason = "clear_flat_corridor"
            else:
                self.stable[i] = 0
                reason = "unobserved_entry"
        self.phase[i] = phase
        self.last[i] = dict(phase=phase, reason=reason, requested_vx_m_s=float(request[0]), forward_vx_m_s=float(out[0]),
                            edge_m=None if e is None else e.x, center_offset_m=None if e is None else e.center,
                            yaw_error_rad=None if e is None else float(-np.arctan(e.slope)), rise_m=None if e is None else e.rise,
                            swing_foot=self.swing[i], toe_clearance_m=clearance, heel_clearance_m=heel_clearance,
                            stable_support_proxy=bool(quiet))
        return out
