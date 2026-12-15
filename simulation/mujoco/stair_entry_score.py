# Author: Codex (IIC)
"""Adapt live MuJoCo solver contacts to the 500 Hz training safety and support rules."""
from copy import copy
import math

import mujoco
import numpy as np

from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_course import (
    Contact, Course, CourseTracker, FLOOR, IMPACT_GAIT_RULE_ID, OrderedSupports, MAX_SUPPORT_SLIP, PHYSICS_DT,
    strict_course_report_valid,
)
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID


class EntryScore:
    def __init__(self, robot, course, *, diagnostic_after_slip=False):
        self.robot = robot
        self.model = model = robot.model
        truth = robot.truth
        self.course = Course(course, truth["riser_height_m"], steps=truth["step_count"],
                             going_m=truth["going_m"], approach_m=truth["start_x_m"], safe_finish=True)
        if model.opt.timestep != PHYSICS_DT or truth["width_m"] != self.course.truth["width_m"]:
            raise ValueError("Scoring requires the same 2 ms clock and course width")
        joints = list(robot.audit.names)
        ankles = [[joints.index(side + "_ankle_" + axis + "_joint") for axis in ("pitch", "roll")]
                  for side in ("left", "right")]
        tracker_args = (model.body_mass.sum(), ankles, np.linalg.norm(model.opt.gravity))
        self.tracker = CourseTracker(self.course, *tracker_args)
        self.diagnostic_tracker = None
        self.diagnostic_terminal = None
        if diagnostic_after_slip:
            diagnostic_course = copy(self.course)
            diagnostic_course.safe_finish = False
            diagnostic_course.gait_rule_id = IMPACT_GAIT_RULE_ID
            self.diagnostic_tracker = CourseTracker(diagnostic_course, *tracker_args)
        self.surfaces = {i: model.geom(i).name for i in range(model.ngeom)
                         if model.geom(i).name in self.course.surface_names}
        self.foot = {i: robot.feet.index(int(body)) for i, body in enumerate(model.geom_bodyid) if body in robot.feet}
        self.scratch = mujoco.MjData(model)
        self.bodies = [robot.torso, *robot.feet]
        self.tick = 0
        self.phase = "start"
        self.load_n = np.zeros(2)
        self.first = self.first_impact = self.first_ordered = self.terminal = None
        self.first_tread_support = OrderedSupports(1)
        self.pre_twist = np.empty((3, 6))
        self.pre_xyz = np.empty((3, 3))
        self.wrench = np.empty(6)
        self.risk_zeros = np.zeros(len(joints))

    def _kinematics(self):
        m, d, live = self.model, self.scratch, self.robot.data
        d.qpos[:] = live.qpos
        d.qvel[:] = live.qvel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)

    def before_step(self):
        self._kinematics()
        d = self.scratch
        self.pre_xyz[:] = d.xpos[self.bodies]
        mat = d.xmat[self.robot.torso].reshape(3, 3)
        self.yaw = math.degrees(math.atan2(mat[1, 0], mat[0, 0]))
        for j, body in enumerate(self.bodies):
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_XBODY, body, self.pre_twist[j], 0)

    def _surface(self, name, point):
        # MuJoCo standalone ascent uses an infinite ground plane for its flat approach.
        if (self.course.kind == "up" and name == FLOOR and self.course.inside(point)
                and point[0] <= self.course.truth["start_x_m"]):
            return self.course.approach_name
        return name

    def _contacts(self):
        live, m = self.robot.data, self.model
        contacts, body_loads, encounter = [], {}, []
        body_impact = None
        self.load_n.fill(0.)
        tread_load, tread_weighted = np.zeros(2), np.zeros(2)
        for index, c in enumerate(live.contact):
            a, b = map(int, c.geom)
            if (a in self.surfaces) == (b in self.surfaces):
                continue
            terrain_first = a in self.surfaces
            ground, other = (a, b) if terrain_first else (b, a)
            mujoco.mj_contactForce(m, live, index, self.wrench)
            force = float(self.wrench[0])
            if force <= 0.:
                continue
            point = c.pos
            normal = c.frame[:3] if terrain_first else -c.frame[:3]
            top = bool(normal[2] >= MIN_TOP_NORMAL_Z)
            surface = self._surface(self.surfaces[ground], point)
            foot = self.foot.get(other)
            body = int(m.geom_bodyid[other])
            link = m.body(body).name
            if foot is not None:
                twist = self.pre_twist[foot + 1]
                velocity = twist[3:] + np.cross(twist[:3], point - self.pre_xyz[foot + 1])
                speed = float(np.linalg.norm(velocity - (velocity @ normal) * normal))
                contacts.append(Contact(surface, foot, force, speed, top, tuple(point), tuple(normal), float(c.dist)))
                if top:
                    self.load_n[foot] += force
                    if surface == "iic_tread_1":
                        tread_load[foot] += force
                        tread_weighted[foot] += force * speed
            else:
                body_loads[link] = body_loads.get(link, 0.) + force * max(float(normal[2]), 0.)
                if body_impact is None or body_impact["normal_n"] < force:
                    body_impact = dict(link=link, surface=surface, normal_n=force, point_w=point.tolist(),
                                       normal_w=normal.tolist(), separation_m=float(c.dist))
            if self.first is None or self.first_impact is None:
                lip = (self.course.kind == "down" and surface == self.course.approach_name and
                       (foot is None or not top) and abs(point[0] - self.course.truth["start_x_m"]) <= .02)
                if lip or surface in self.tracker.treads:
                    kind = "body" if foot is None else "top" if top else "side"
                    local_x = float((m.geom_pos[other])[0]) if foot is not None else None
                    encounter.append(dict(link=link, surface=surface, face=kind, normal_n=force,
                                          normal_w=normal.tolist(), xyz_m=point.tolist(), sole_geom_x_m=local_x,
                                          sole_region=("toe" if local_x >= 0 else "heel") if foot is not None else None))
        qualified = (tread_load >= self.tracker.threshold) & (tread_weighted <= MAX_SUPPORT_SLIP * tread_load)
        self.first_tread_support.update(qualified[None, :], self.tick)
        if self.first_ordered is None and self.first_tread_support.levels:
            self.first_ordered = self._stamp()
        return contacts, body_loads, body_impact, encounter

    def _stamp(self):
        return dict(tick=self.tick, phase=self.phase, solver_pre_s=(self.tick - 1) * PHYSICS_DT,
                    torso_xyz_m=self.pre_xyz[0].tolist(), torso_yaw_deg=self.yaw)

    def after_step(self, command):
        """Call only on accepted candidates before the solver's contacts are refreshed."""
        self.tick += 1
        contacts, loads, impact, encounter = self._contacts()
        if encounter:
            event = dict(**self._stamp(), contacts=encounter)
            if self.first is None:
                self.first = event
            if self.first_impact is None and any(c["face"] != "top" for c in encounter):
                self.first_impact = event
        active = [t for t in (self.tracker, self.diagnostic_tracker) if t is not None and t.outcome is None]
        if active:
            self._kinematics()
            d, torso = self.scratch, self.robot.torso
            twist = np.empty(6)
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_XBODY, torso, twist, 0)
            # The unused reward-only risk/clip terms are zero. Hardware acceptance is checked by the runner.
            for tracker in active:
                _, reason = tracker.step(
                    d.xpos[torso], twist[3:], d.xmat[torso, 8], contacts, self.risk_zeros, 0., command,
                    foot_xyz=d.xpos[self.robot.feet], heading_forward_x=d.xmat[torso, 0],
                    nonfoot_upward_load_n=sum(loads.values()), nonfoot_impact=impact, nonfoot_support_by_link=loads)
                if reason and tracker is self.tracker:
                    self.terminal = dict(tick=self.tick, phase=self.phase, cause=reason)
                elif reason:
                    self.diagnostic_terminal = dict(tick=self.tick, phase=self.phase, cause=reason)
        return self.tracker.outcome

    def terminate(self, reason):
        if self.tracker.outcome is None:
            self.tracker.terminate(reason)
            self.terminal = dict(tick=self.tick, phase=self.phase, cause=reason)
        return self.tracker.outcome

    def report(self):
        report = self.tracker.report()
        return dict(strict=report, safe_complete=strict_course_report_valid(report, expected_rule_id=SAFE_GAIT_RULE_ID),
                    terminal=self.terminal, diagnostic_terminal=self.diagnostic_terminal,
                    accepted_ticks=self.tick, first_stair_contact=self.first,
                    first_stair_impact=self.first_impact, first_stable_tread_support=self.first_ordered,
                    collision_on_first_stair_contact=bool(self.first and self.first_impact
                                                         and self.first["tick"] == self.first_impact["tick"]))
