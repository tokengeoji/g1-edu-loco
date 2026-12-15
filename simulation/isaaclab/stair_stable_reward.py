# Author: Codex (IIC)
"""Train-only ordered support rewards, in 500 Hz accepted simulation time."""
from collections import deque
import math

import numpy as np

from simulation.isaaclab.stair_contact_curriculum import ContactResponse

DT = .002
DWELL = 75
MEAN_TICKS = 10
PATH_LIMIT_M = .005
HEAVY_FAILURES = {"fall", "loss_of_balance", "body_collision", "hardware_limit_exceeded"}
TERMS = ("stable_step", "finish", "stop_tracking", "approach", "loaded_slip_m", "joint_risk_s",
         "contact_impulse", "failure", "unfinished")


class StableContactResponse(ContactResponse):
    mode = "stable-support-grace"

    def __init__(self, last_tick, ticks):
        super().__init__(last_tick)
        self.window_ticks = ticks
        self.impulse = 0.
        self.delta_impulse = 0.

    def over_side_budget(self, lateral_n):
        self.impulse += lateral_n * DT
        return super().over_side_budget(lateral_n) or self.impulse >= .4

    def observe_tick(self, *args):
        # Price only a minor contact inside the response window. A hard first
        # impact terminates immediately and already receives the safety penalty.
        active = self.start is not None
        before = self.impulse
        deferred, reason = super().observe_tick(*args)
        self.delta_impulse = max(0., min(.4, self.impulse) - min(.4, before)) if active or deferred else 0.
        return deferred, reason


class SupportWindow:
    def __init__(self):
        self.speed = deque(maxlen=DWELL)
        self.transfer = 0

    def clear(self):
        self.speed.clear()
        self.transfer = 0

    def update(self, eligible, speed, transferred):
        if not eligible:
            self.clear()
            return False
        self.speed.append(speed)
        self.transfer = self.transfer + 1 if transferred else 0
        if len(self.speed) < DWELL or self.transfer < 20:
            return False
        signal = np.asarray(self.speed)
        if DT * signal.sum() > PATH_LIMIT_M:
            return False
        block_sums = np.convolve(signal, np.ones(MEAN_TICKS), mode="valid")
        return bool(block_sums.max() <= MEAN_TICKS * .06)


class StableProgress:
    def __init__(self, course, weight):
        self.course = course
        self.weight = weight
        self.route = course.up_treads + course.down_treads
        self.bounds = {b["name"]: (b["pos"][0]-b["size"][0], b["pos"][0]+b["size"][0])
                       for b in course.boxes}
        self.windows = [SupportWindow(), SupportWindow()]
        self.level = 0
        self.last_foot = None
        self.finished = False
        self.stop_credit = 0.

    def observe(self, contacts, crossing):
        if self.level == len(self.route):
            return False
        flight_change = self.course.kind == "continuous" and self.level == self.course.steps
        if flight_change and not crossing:
            return False
        target = self.route[self.level]
        total = 0.
        sums = np.zeros((2, 5))
        for c in contacts:
            if c.normal_n <= 0 or not c.is_top:
                continue
            fz = c.normal_n * c.normal_w[2]
            total += fz
            if c.surface == target:
                x, y, _ = c.point_w
                sums[c.foot] += (fz, fz*x, fz*y, c.normal_n*c.slip_m_s, c.normal_n)
        lane_y = self.course.collider_geometry["lane_world_y_m"]
        left, right = self.bounds[target]
        for foot, (fz, mx, my, tangent, n) in enumerate(sums):
            eligible = fz >= .35 * self.weight and (self.last_foot != foot or flight_change)
            if eligible:
                x, y = mx/fz, my/fz - lane_y
                eligible = min(x-left, right-x, self.course.half_width-abs(y)) >= .015
            if self.windows[foot].update(eligible, tangent/n if n else 0., 2*fz >= total):
                self.level += 1
                self.last_foot = foot
                for window in self.windows:
                    window.clear()
                return True
        return False

    def rewards(self, tracker, contacts, raw, reason, deferred, xyz, velocity, command, yaw_rate, landing_load):
        out = dict.fromkeys(TERMS, 0.)
        out["loaded_slip_m"] = -.5 * raw["loaded_slip_m"]
        out["joint_risk_s"] = -.2 * raw["joint_risk_s"]
        guard = tracker.training_contact
        if isinstance(guard, StableContactResponse):
            out["contact_impulse"] = -.5 * guard.delta_impulse / .4
        if deferred or reason not in (None, "complete", "deadline"):
            for window in self.windows:
                window.clear()
            return out
        out["approach"] = .1 * raw.get("approach", 0.)
        out["stable_step"] = float(self.observe(contacts, tracker.crossing_s is not None))
        if (not self.finished and self.level == len(self.route) and self.course.at_destination(xyz)
                and landing_load.max() >= tracker.threshold):
            out["finish"] = 1.25
            self.finished = True
        if not np.any(command) and np.all(tracker.value_load >= tracker.threshold):
            error = (np.linalg.norm(velocity) / .1)**2 + (yaw_rate / .2)**2
            delta = min(.3-self.stop_credit, .15 * DT * math.exp(-error))
            out["stop_tracking"] = delta
            self.stop_credit += delta
        return out

    @staticmethod
    def terminal(reason, hazards):
        if reason in hazards:
            return {"failure": -4. if reason in HEAVY_FAILURES else -3.25}
        return {} if reason == "complete" else {"unfinished": -.25}
