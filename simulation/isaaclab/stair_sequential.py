# Author: Codex
"""Sequential course assignment and six-term stair episode ledger."""

import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_course import FLOOR, LANDING, SUPPORT_STEPS, Course, CourseTracker

DIRECTIONS = ("up", "down")
RISE_M = 0.17
GOING_M = 0.33
STEPS = 4
HORIZON_S = 10.0
TERMS = ("step", "destination", "standing", "failure", "time", "unfinished")
POSITION_LIMIT_TICKS = 150
TORQUE_SPEED_LIMIT_TICKS = 50
POSITION_MARGIN_RAD = 0.05


class FourStepCourse(Course):
    def __init__(self, kind):
        if kind not in DIRECTIONS:
            raise ValueError("Expected one independent up or down flight")
        super().__init__(kind, RISE_M, steps=STEPS, going_m=GOING_M)
        self.gait_rule_id = "sequential-stairs"
        self.horizon_s = HORIZON_S

    def metadata(self):
        return dict(super().metadata(), geometry_profile="four-step-170x330mm",
                    proposed_heights_m=(RISE_M,), training_goings_m=(GOING_M,),
                    proposed_course_mix=dict.fromkeys(DIRECTIONS, 0.5))


def panel(stage, count):
    """Keep each lane on the same flight through resets, evaluation and training."""
    if stage != 1 or count < 2 or count % 2:
        raise ValueError("The single stage requires one or more pairs of up/down lanes")
    return [FourStepCourse(DIRECTIONS[i % 2]) for i in range(count)]


class SequentialTracker(CourseTracker):
    def __init__(self, course, mass, ankles):
        super().__init__(course, mass, ankles)
        self.reward_profile = "sequential-six"
        self.route = course.up_treads + course.down_treads
        self.level = self.dwell = self.start_hold = self.end_hold = 0
        self.start_paid = self.departed = False
        self.slip = None

    def step(
        self,
        root_xyz,
        root_linear_velocity,
        upright,
        contacts,
        joint_risk,
        clip_fraction,
        velocity_command,
        *,
        foot_xyz,
        nonfoot_impact,
        yaw_rate,
        **unused,
    ):
        self.tick += 1
        reward = dict.fromkeys(TERMS, 0.0)
        reward["time"] = -0.04 if self.tick % 10 == 1 else 0.0
        c = self.course
        if (
            not c.inside(root_xyz)
            or any(not c.inside(f) for f in foot_xyz)
            or any(ct.surface == FLOOR and ct.normal_n > 0 for ct in contacts)
        ):
            reason = "course_exit"
        elif upright < 0.50 or root_xyz[2] < c.support_height(root_xyz) + 0.40:
            reason = "fall"
        elif nonfoot_impact:
            reason = "body_collision"
        else:
            reason = None
        if reason is None:
            force, speed, _, _ = self._collect_contacts(contacts)
            self.value_load = force.sum(axis=0)
            self.value_slip_speed = speed.sum(axis=0) / np.maximum(self.value_load, 1e-9)
            if self.level < len(self.route):
                load = force[self.surfaces[self.route[self.level]]].max()
                self.dwell = self.dwell + 1 if load >= 0.35 * self.weight else 0
                if self.dwell >= SUPPORT_STEPS:
                    flight = self.up if self.level < len(c.up_treads) else self.down
                    flight.levels += 1
                    self.level += 1
                    self.dwell = 0
                    reward["step"] = 15.0
            landing = force[self.surfaces[LANDING]]
            if (
                self.landing_first_reached_s is None
                and self.level == len(self.route)
                and c.at_destination(root_xyz)
                and landing.max() >= self.threshold
            ):
                self.landing_first_reached_s = self.elapsed_s
                reward["destination"] = 40.0
            arrived = self.landing_first_reached_s is not None
            still = upright >= 0.8 and np.linalg.norm(root_linear_velocity) <= 0.1 and abs(yaw_rate) <= 0.2
            self.departed |= self.level > 0 or root_xyz[0] >= c.truth["start_x_m"]
            start = force[self.surfaces[c.approach_name]]
            self.start_hold = (
                self.start_hold + 1 if still and not self.departed and start.min() >= self.threshold else 0
            )
            if self.start_hold == 500 and not self.start_paid:
                self.start_paid = True
                reward["standing"] = 5.0
            self.end_hold = (
                self.end_hold + 1
                if arrived and still and c.at_destination(root_xyz) and landing.min() >= self.threshold
                else 0
            )
            if self.end_hold == 500:
                reward["standing"] += 5.0
                reason = "complete"
            elif self.tick >= round(c.horizon_s * 500):
                reason = "deadline"
        if reason:
            for key, number in self.terminate(reason).items():
                reward[key] += number
        return reward, reason

    def terminate(self, reason):
        if self.outcome is not None:
            raise RuntimeError("Episode already ended")
        self.outcome = reason
        if reason == "deadline":
            return {"unfinished": -20.0 if self.landing_first_reached_s is None else 0.0}
        if reason == "complete":
            return {}
        result = {"failure": -100.0}
        if reason == "hardware_limit_exceeded" and self.tick % 10 == 0:
            result["time"] = -0.04
        return result

    def report(self):
        return {
            "max_step_reached": self.level,
            "destination": self.landing_first_reached_s is not None,
            "start_standing": self.start_paid,
            "success_terminated": self.outcome == "complete",
        }


def sustained_excess(previous, over_limit):
    return (previous + 1) * over_limit


def urdf_position_bounds(names, device):
    import torch

    source = Path(__file__).with_name("g1_29dof_urdf_position_limits.json")
    limits = json.loads(source.read_text())["limits_rad"]
    if set(names) != limits.keys() or len(names) != 29:
        raise ValueError("Expected the 29 named G1 URDF joints")
    return torch.tensor([limits[n] for n in names], device=device, dtype=torch.float64).T


def hardware_trip(q, dq, torque, bounds, speed_cap, torque_cap, counts):
    import torch

    lower, upper = bounds
    position = q.double()
    over = torch.stack(((position < lower) | (position > upper),
                        dq.abs() > speed_cap, torque.abs() > torque_cap))
    counts = sustained_excess(counts, over)
    tripped = counts >= TORQUE_SPEED_LIMIT_TICKS
    tripped[0] = ((counts[0] >= POSITION_LIMIT_TICKS)
                  | (position < lower - POSITION_MARGIN_RAD)
                  | (position > upper + POSITION_MARGIN_RAD))
    return counts, tripped
