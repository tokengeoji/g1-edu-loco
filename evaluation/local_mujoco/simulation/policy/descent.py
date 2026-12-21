# Author: Codex (IIC)
"""Count ordered supports using solver contacts from accepted physics intervals."""
import math

import mujoco
import numpy as np


def foot_geom_sides(model, feet):
    sides = np.full(model.ngeom, -1, dtype=int)
    for side, body in enumerate(feet):
        sides[model.geom_bodyid == body] = side
    return sides


def loaded_contacts(model, data, sides):
    """Yield (surface geom, foot side, positive normal force) on upward-facing contacts."""
    wrench = np.empty(6)
    for idx, contact in enumerate(data.contact):
        g0, g1 = contact.geom
        foot, surface, normal_z = sides[g1], g0, contact.frame[2]
        if foot < 0:
            foot, surface, normal_z = sides[g0], g1, -contact.frame[2]
        if foot < 0 or normal_z < .95 or contact.dist > 0:
            continue
        mujoco.mj_contactForce(model, data, idx, wrench)
        if wrench[0] > 0:
            yield surface, foot, wrench[0]


def loaded_contacts_with_pos(model, data, sides):
    """Yield (surface geom, foot side, positive normal force, contact pos) on upward-facing contacts."""
    wrench = np.empty(6)
    for idx, contact in enumerate(data.contact):
        g0, g1 = contact.geom
        foot, surface, normal_z = sides[g1], g0, contact.frame[2]
        if foot < 0:
            foot, surface, normal_z = sides[g0], g1, -contact.frame[2]
        if foot < 0 or normal_z < .95 or contact.dist > 0:
            continue
        mujoco.mj_contactForce(model, data, idx, wrench)
        if wrench[0] > 0:
            yield surface, foot, wrench[0], contact.pos


class OrderedSupports:
    """Either lead foot, then a qualifying opposite foot at every successive elevation."""
    def __init__(self, levels, model):
        self.threshold_n = .10 * float(model.body_mass.sum()) * np.linalg.norm(model.opt.gravity)
        self.min_steps = round(.040 / model.opt.timestep)
        self.consecutive = np.zeros((levels, 2), dtype=int)
        self.completed = np.zeros((levels, 2), dtype=bool)
        self.qualified_s = np.full((levels, 2), np.nan)

    def record_support(self, force, time_s=None):
        eligible = np.ones_like(self.completed)
        eligible[1:] = self.completed[:-1, ::-1]
        self.consecutive = np.where(eligible & (force >= self.threshold_n), self.consecutive + 1, 0)
        qualified = self.consecutive >= self.min_steps
        if time_s is not None:
            self.qualified_s[qualified & ~self.completed] = time_s
        self.completed |= qualified

    @property
    def ordered_levels(self):
        return int(self.completed.any(axis=1).sum())

    def timestamps(self):
        return [[float(t) if np.isfinite(t) else None for t in row] for row in self.qualified_s]


class DescentProgress(OrderedSupports):
    def __init__(self, model, terrain, feet):
        levels = terrain["step_count"]
        super().__init__(levels, model)
        self.level_for_geom = np.full(model.ngeom, -1, dtype=int)
        for i in range(levels):
            self.level_for_geom[model.geom(f"iic_tread_{i + 1}").id] = i
        self.level_for_geom[model.geom("iic_landing").id] = levels - 1
        self.floor = model.geom("iic_floor").id
        self.foot_for_geom = foot_geom_sides(model, feet)
        self.floor_contact_s = None

    def observe(self, model, data):
        force = np.zeros_like(self.consecutive, dtype=float)
        for surface, foot, load in loaded_contacts(model, data, self.foot_for_geom):
            level = self.level_for_geom[surface]
            if surface == self.floor:
                self.floor_contact_s = float(data.time - model.opt.timestep)
            elif level >= 0:
                force[level, foot] += load
        self.record_support(force)


class ContinuousProgress:
    """Read one ascent/platform/descent rollout, without modifying dynamics or policy inputs."""
    def __init__(self, model, course, feet, torso):
        self.course = course
        self.torso = torso
        self.dt = model.opt.timestep
        self.sides = foot_geom_sides(model, feet)
        n = course["step_count"]
        self.ascent = OrderedSupports(n, model)
        self.descent = OrderedSupports(n, model)
        self.floor = model.geom("iic_floor").id
        self.upper = model.geom("iic_upper_platform").id
        self.lower = model.geom("iic_landing").id
        self.up_treads = [model.geom(f"iic_tread_{i+1}").id for i in range(n)]
        self.down_treads = [model.geom(f"iic_down_tread_{i+1}").id for i in range(n)]
        self.loads = np.zeros((model.ngeom, 2))
        self.floor_contact_s = self.upper_support_s = self.upper_crossed_s = None
        self.upper_steps = np.zeros(2, dtype=int)
        self.lower_hold_started_s = None
        self.stopped_steps = 0
        self.required_stop_steps = math.ceil(1. / self.dt)
        self.stop_commanded = False

    def observe(self, model, data):
        self.loads.fill(0.)
        for surface, foot, load in loaded_contacts(model, data, self.sides):
            self.loads[surface, foot] += load

        # Solver forces and velocity refer to the interval's pre-integration state.
        end_s = float(data.time)
        pre_s = end_s - self.dt
        if self.loads[self.floor].any():
            self.floor_contact_s = pre_s
            return
        xyz = data.xpos[self.torso]
        if self.upper_crossed_s is None:
            up = self.loads[self.up_treads]
            up[-1] += self.loads[self.upper]  # last ascending tread and platform are flush
            self.ascent.record_support(up, end_s)
        if self.upper_support_s is not None:
            down = self.loads[self.down_treads]
            down[-1] += self.loads[self.lower]  # last descending tread and landing are flush
            self.descent.record_support(down, end_s)
            if (self.upper_crossed_s is None and xyz[0] >= self.course["descent_start_x_m"]
                    and abs(xyz[1]) <= self.course["width_m"] / 2):
                self.upper_crossed_s = pre_s
        else:
            self.upper_steps = np.where(self.loads[self.upper] >= self.ascent.threshold_n, self.upper_steps + 1, 0)
            if np.any(self.upper_steps >= self.ascent.min_steps):
                self.upper_support_s = end_s
        if self.stop_commanded:
            twist = np.empty(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, self.torso, twist, 0)
            in_zone = (self.course["finish_x_m"] <= xyz[0] <= self.course["landing_end_x_m"]
                       and abs(xyz[1]) < self.course["width_m"] / 2 and xyz[2] > self.course["landing_z_m"] + .5)
            stopped = (in_zone and data.xmat[self.torso, 8] > .8 and np.all(self.loads[self.lower] > 0.)
                       and np.linalg.norm(twist[3:5]) <= .10)
            self.stopped_steps = self.stopped_steps + 1 if stopped else 0
            if self.stopped_steps == 1:
                self.lower_hold_started_s = pre_s

    @property
    def stabilized(self):
        return self.stopped_steps >= self.required_stop_steps

    def destination_outcome(self):
        if self.ascent.ordered_levels != self.course["step_count"]:
            return "incomplete_ascent"
        if self.upper_crossed_s is None:
            return "incomplete_upper_crossing"
        if self.descent.ordered_levels != self.course["step_count"]:
            return "incomplete_descent"
        return "landing_stabilized"

    def report(self):
        return dict(ascent_ordered_levels=self.ascent.ordered_levels, descent_ordered_levels=self.descent.ordered_levels,
                    ascent_support_s_by_level_side=self.ascent.timestamps(),
                    descent_support_s_by_level_side=self.descent.timestamps(),
                    upper_support_s=self.upper_support_s, upper_crossed_s=self.upper_crossed_s,
                    lower_hold_started_s=self.lower_hold_started_s, floor_contact_pre_s=self.floor_contact_s,
                    support_threshold_n=self.ascent.threshold_n, support_min_steps=self.ascent.min_steps)


class AscentProgress(OrderedSupports):
    """Track ordered ascent supports and off-course floor exits on a flat-approach stair course."""
    def __init__(self, model, terrain, feet):
        levels = terrain["step_count"]
        super().__init__(levels, model)
        self.terrain = terrain
        self.level_for_geom = np.full(model.ngeom, -1, dtype=int)
        for i in range(levels):
            self.level_for_geom[model.geom(f"iic_tread_{i + 1}").id] = i
        self.level_for_geom[model.geom("iic_landing").id] = levels - 1
        self.floor = model.geom("iic_floor").id
        self.foot_for_geom = foot_geom_sides(model, feet)
        self.floor_contact_s = None
        self.half_width_m = terrain["width_m"] / 2.0
        self.start_x_m = terrain["start_x_m"]

    def observe(self, model, data):
        force = np.zeros_like(self.consecutive, dtype=float)
        for surface, foot, load, pos in loaded_contacts_with_pos(model, data, self.foot_for_geom):
            if surface == self.floor:
                # On the ascent scene, iic_floor serves as the [-1.0, start_x_m] x [-W/2, W/2] approach.
                # Stepping onto iic_floor outside that corridor is a course exit.
                cx, cy = float(pos[0]), float(pos[1])
                if abs(cy) > self.half_width_m or cx < -1.0 or cx > self.start_x_m + 0.01:
                    self.floor_contact_s = float(data.time - model.opt.timestep)
                    return
            else:
                level = self.level_for_geom[surface]
                if level >= 0:
                    force[level, foot] += load
        self.record_support(force, float(data.time))


class StrictLandingHold:
    """500 Hz arrival-landing stability monitor matching the benchmark completion rule."""
    def __init__(self, model, course, feet, torso, hold_s=1.0):
        self.course = course
        self.torso = torso
        self.dt = model.opt.timestep
        self.sides = foot_geom_sides(model, feet)
        self.landing = model.geom("iic_landing").id
        self.threshold_n = 0.10 * float(model.body_mass.sum()) * np.linalg.norm(model.opt.gravity)
        self.required_steps = math.ceil(hold_s / self.dt) if hold_s > 0 else 0
        self.stop_commanded = False
        self.consecutive = 0
        self.max_consecutive = 0
        self.hold_started_s = None
        self.hold_completed_s = None

    def observe(self, model, data, *, floor_contact=False):
        if self.required_steps <= 0:
            return
        if floor_contact or not self.stop_commanded:
            self.consecutive = 0
            return
        loads = np.zeros(2, dtype=float)
        for surface, foot, load in loaded_contacts(model, data, self.sides):
            if surface == self.landing:
                loads[foot] += load
        xyz = data.xpos[self.torso]
        upright = float(data.xmat[self.torso, 8])
        twist = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, self.torso, twist, 0)
        speed_3d = float(np.linalg.norm(twist[3:6]))
        in_zone = (
            self.course["finish_x_m"] <= xyz[0] <= self.course["landing_end_x_m"]
            and abs(xyz[1]) < self.course["width_m"] / 2.0
            and xyz[2] > self.course["landing_z_m"] + 0.5
        )
        ok = (
            in_zone
            and upright > 0.8
            and speed_3d <= 0.10
            and loads[0] >= self.threshold_n
            and loads[1] >= self.threshold_n
        )
        if ok:
            self.consecutive += 1
            if self.consecutive == 1:
                self.hold_started_s = float(data.time - self.dt)
            if self.consecutive > self.max_consecutive:
                self.max_consecutive = self.consecutive
            if self.consecutive >= self.required_steps and self.hold_completed_s is None:
                self.hold_completed_s = float(data.time)
        else:
            self.consecutive = 0

    @property
    def completed(self):
        return self.required_steps > 0 and self.consecutive >= self.required_steps

    def report(self):
        return dict(
            required_steps=self.required_steps,
            threshold_n=float(self.threshold_n),
            max_consecutive_steps=int(self.max_consecutive),
            max_consecutive_s=float(self.max_consecutive * self.dt),
            terminal_consecutive_steps=int(self.consecutive),
            completed=bool(self.completed),
            hold_started_s=self.hold_started_s,
            hold_completed_s=self.hold_completed_s,
        )
