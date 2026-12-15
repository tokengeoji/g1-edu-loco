# Author: Codex (IIC)
"""Isaac stair geometry, accepted-step rewards and course termination.

Reward terms returned by step() and terminate() are already weighted. Sum
them over the accepted physics intervals and any terminal event that belong
to the same sampled policy action. Course truth stays on the task side.
"""
from dataclasses import dataclass
import math
import os

import numpy as np

from simulation.isaaclab.stair_signal_config import ppo_discount, reward_profile
from simulation.isaaclab.stair_contact_curriculum import ContactResponse
from simulation.isaaclab.stair_contacts import FOOT_NAMES, MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, command_protocol, operator_clock_command
from simulation.isaaclab.stair_slip import LoadedFootSlip, SAFE_GAIT_RULE_ID, slip_criteria, slip_report_valid
from simulation.mujoco.terrain_scene import course_boxes, route_surface


LEGACY_HEIGHTS_M = (.05, .065, .10, .15)
HEIGHTS_M = (*LEGACY_HEIGHTS_M, .20)
GEOMETRY_PROFILE = "tread-going-250-300mm-rise-50-200mm-v2"
TRAIN_GOINGS_M = (.25, .26, .275, .29, .30)
COLLIDER_TOLERANCE_M = .0001
KINDS = {"up": "stairs", "down": "stairs_down", "continuous": "stairs_up_down"}
COURSE_MIX = {"up": .4, "down": .4, "continuous": .2}
PHYSICS_DT = .002
POLICY_DT = .02
POLICY_STEPS = round(POLICY_DT / PHYSICS_DT)
SUPPORT_STEPS = round(.04 / PHYSICS_DT)
MAX_SUPPORT_SLIP = .20
SWING_STEPS = round(.02 / PHYSICS_DT)
HOLD_STEPS = round(1. / PHYSICS_DT)
IMPACT_GAIT_RULE_ID = "impact-free-balanced-route-v2"
# Exact previous 75-condition v2 source. Its default course, reward and guards are retained.
PRIOR_IMPACT_COURSE_SHA256 = "eff9889da236288cca3bce713d3bc99ffadb0af001390c1c10807bac5478adeb"
_safe_setting = os.environ.get("G1_STAIR_SAFE_FINISH", "0")
if _safe_setting not in ("0", "1"):
    raise ValueError("G1_STAIR_SAFE_FINISH must be 0 or 1")
SAFE_FINISH = _safe_setting == "1"
GAIT_RULE_ID = SAFE_GAIT_RULE_ID if SAFE_FINISH else IMPACT_GAIT_RULE_ID
LEGACY_GAIT_RULE_ID = "legacy-unchecked-gait"
MIN_SUPPORT_BODYWEIGHT = .1
MIN_UPRIGHT = .8
FLOOR = "iic_floor"
UPPER = "iic_upper_platform"
LANDING = "iic_landing"

WEIGHTS = {
    "approach": .25, "support": 1., "platform": .25,
    "side_impulse_bws": -.25, "loaded_slip_m": -.5, "over_bodyweight_s": -.5,
    "clip_s": -.5, "joint_risk_s": -.2, "support_ankle_risk_s": -.2, "time_s": -.02,
    "finish": 4., "unfinished": -3., "hazard": -.5,
}
HAZARDS = {"hardware_limit_exceeded", "course_exit", "fall", "nonfoot_support", "backward_facing",
           "body_collision", "foot_side_collision", "loss_of_balance", "loaded_foot_slip"}


def strict_course_report_valid(support, *, expected_rule_id=GAIT_RULE_ID):
    """Require positive coverage of all physical guard ticks for a clean completion."""
    ticks = support.get("accepted_steps")
    upright = support.get("min_torso_upright")
    return (expected_rule_id in (SAFE_GAIT_RULE_ID, IMPACT_GAIT_RULE_ID)
            and support.get("outcome") == "complete" and support.get("gait_rule_id") == expected_rule_id
            and type(ticks) is int and ticks > 0
            and (expected_rule_id != SAFE_GAIT_RULE_ID or slip_report_valid(support, ticks))
            and support.get("contact_balance_route_checked_ticks") == ticks
            and support.get("gait_checked_ticks") == ticks and support.get("route_exit_observed") is False
            and "forbidden_contact" in support and support["forbidden_contact"] is None
            and "gait_violation" in support and support["gait_violation"] is None
            and isinstance(upright, (int, float)) and math.isfinite(upright) and upright >= MIN_UPRIGHT)


def common_gait_rule(courses):
    rules = {course.gait_rule_id for course in courses}
    if len(rules) != 1:
        raise ValueError("A single simulator rollout must have one shared gait rule")
    return rules.pop()


def compatible_course_source(recorded_sha, current_sha, rule):
    return recorded_sha == current_sha or (rule == IMPACT_GAIT_RULE_ID and recorded_sha == PRIOR_IMPACT_COURSE_SHA256)


class Course:
    """Named MuJoCo-comparable boxes with full standalone and continuous routes."""

    def __init__(self, kind, rise_m, *, steps=4, going_m=.35, approach_m=.85, speed_m_s=.5,
                 command_start_s=1., safe_finish=SAFE_FINISH, stable_support=False):
        if kind not in KINDS:
            raise ValueError(f"unknown course: {kind}")
        if (not isinstance(steps, int) or steps < 1
                or any(not math.isfinite(v) or v <= 0 for v in (rise_m, going_m, approach_m, speed_m_s))):
            raise ValueError("course dimensions, number of steps and speed must be positive")
        if not math.isfinite(command_start_s) or command_start_s < 0:
            raise ValueError("course command start time must be finite and nonnegative")
        self.stable_support = stable_support
        self.kind = kind
        if type(safe_finish) is not bool:
            raise ValueError("safe_finish requires a boolean")
        self.safe_finish = safe_finish
        self.gait_rule_id = SAFE_GAIT_RULE_ID if safe_finish else IMPACT_GAIT_RULE_ID
        self.rise_m = rise_m
        self.going_m = going_m
        self.collider_geometry = None
        self.steps = steps
        self.speed_m_s = speed_m_s
        self.command_start_s = command_start_s
        self.command_protocol = command_protocol()
        self.horizon_s = 24. if kind == "continuous" else 12.
        self.pre_waypoint_horizon_s = None
        # The directional replay puts +2 on one flight. The continuous
        # replay puts +1 on each of two flights.
        self.reward_weights = dict(WEIGHTS, support=1. if kind == "continuous" else 2.)
        self.boxes, self.truth = course_boxes(KINDS[kind], step_height=rise_m, step_depth=going_m,
                                              steps=steps, approach_m=approach_m)
        self.approach_name = "iic_upper_approach" if kind == "down" else "iic_approach"
        # Bound the ascending approach like the continuous and standalone
        # descent approaches. Keep all walking tops identical to MuJoCo.
        if kind == "up":
            self.truth.update(ground_z_m=-.02, approach_start_x_m=-1.)
            self.boxes.insert(0, route_surface(self.approach_name, -1., approach_m, 0., -.02,
                                               self.truth["width_m"]))
        self.start_bound = self.truth.get("approach_start_x_m", self.truth.get("upper_start_x_m"))
        self.half_width = self.truth["width_m"] / 2
        self.spawn_floor_z = self.truth["upper_z_m"] if kind == "down" else 0.
        self.surface_names = (*[box["name"] for box in self.boxes], FLOOR)
        self.up_treads = tuple(f"iic_tread_{i + 1}" for i in range(steps)) if kind != "down" else ()
        self.down_treads = ()
        if kind != "up":
            prefix = "iic_down_tread" if kind == "continuous" else "iic_tread"
            self.down_treads = tuple(f"{prefix}_{i + 1}" for i in range(steps))
        self._edges = np.asarray([box["pos"][0] + box["size"][0] for box in self.boxes])
        self._heights = np.asarray([box["pos"][2] + box["size"][2] for box in self.boxes])

    def inside(self, xyz):
        x, y = xyz[:2]
        return self.start_bound <= x <= self.truth["landing_end_x_m"] and abs(y) < self.half_width

    def support_height(self, xyz):
        if not self.inside(xyz):
            return self.truth["ground_z_m"]
        i = int(np.searchsorted(self._edges, xyz[0], side="right"))
        return self._heights[min(i, len(self._heights) - 1)]

    def at_destination(self, xyz):
        return self.inside(xyz) and xyz[0] >= self.truth["finish_x_m"]

    def velocity_command(self, root_xyz, *, accepted_tick=None):
        """Geometry-conditioned task command, passed to the Actor as (vx, vy, yaw rate)."""
        if hasattr(self, "long_forward_ticks"):
            if accepted_tick is None:
                raise ValueError("Long courses require the accepted physics clock")
            moving = 500 <= accepted_tick < 500 + self.long_forward_ticks
            return [self.speed_m_s if moving else 0., 0., 0.]
        if self.command_protocol == OPERATOR_CLOCK_PROTOCOL:
            if accepted_tick is None:
                raise ValueError("External operator command requires an explicit clock")
            return operator_clock_command(accepted_tick)
        return [0. if self.at_destination(root_xyz) else self.speed_m_s, 0., 0.]

    def metadata(self):
        geometry = {}
        if self.rise_m in HEIGHTS_M and TRAIN_GOINGS_M[0] <= self.going_m <= TRAIN_GOINGS_M[-1]:
            geometry = dict(geometry_profile=GEOMETRY_PROFILE, training_goings_m=TRAIN_GOINGS_M,
                            proposed_course_mix={kind: 1 / len(KINDS) for kind in KINDS})
        if self.collider_geometry is not None:
            geometry["collider_geometry"] = self.collider_geometry
        return {
            "kind": self.kind, "geometry": self.truth, "surface_names": self.surface_names,
            "spawn_floor_z_m": self.spawn_floor_z, "horizon_s": self.horizon_s,
            "speed_m_s": self.speed_m_s, "command_start_s": self.command_start_s,
            "command_protocol": self.command_protocol,
            "proposed_course_mix": dict(COURSE_MIX), **geometry,
            "proposed_heights_m": HEIGHTS_M if geometry.get("geometry_profile") else LEGACY_HEIGHTS_M,
            "physics_dt_s": PHYSICS_DT, "policy_dt_s": POLICY_DT,
            "reward_profile": reward_profile(), "reward_weights": dict(self.reward_weights), "support_min_bodyweight_fraction": MIN_SUPPORT_BODYWEIGHT,
            "support_min_s": .04, "support_max_tangential_speed_m_s": MAX_SUPPORT_SLIP,
            "gait_rule_id": self.gait_rule_id, "nonfoot_support_min_bodyweight_fraction": MIN_SUPPORT_BODYWEIGHT,
            **({"loaded_slip_criteria": slip_criteria()} if self.safe_finish else {}),
            "gait_violation_min_s": SUPPORT_STEPS * PHYSICS_DT, "course_heading": [1., 0., 0.],
            "terrain_collision_rule": "first positive normal force on any non-sole link or non-top sole contact",
            "foot_top_min_normal_z": MIN_TOP_NORMAL_Z, "min_torso_upright": MIN_UPRIGHT,
            "route_checks": ["torso_origin", "both_foot_origins", "floor_contact"],
            "finish_hold_s": 1., "finish_bilateral_contact_hz": 500,
            "finish_body_check_hz": PHYSICS_DT ** -1, "finish_min_bodyweight_fraction_per_foot": .1,
            "finish_max_root_speed_m_s": .1, "legacy_finish_sample_hz": POLICY_DT ** -1,
            "gamma": ppo_discount(), "gae_lambda": .95,
            **(dict(reward_profile="stable-step-v1", stable_dwell_s=.15, speed_average_s=.02,
                    stable_max_tangent_m_s=.06, stable_slip_path_m=.005, interior_margin_m=.015,
                    stable_load_bw=.35, transfer_min_share=.5, transfer_min_s=.04,
                    reward_weights=dict(stable_step=1., finish=1.25, stop_tracking_per_s=.15, approach=.10,
                                        loaded_slip_m=-.5, joint_risk_s=-.2, contact_impulse_per_ns=-1.25,
                                        fall_or_hardware=-4., other_hazard=-3.25, unfinished=-.25))
               if self.stable_support else {}),
            **(dict(command_protocol="long-flight-clock-v1", long_forward_ticks=self.long_forward_ticks)
               if hasattr(self, "long_forward_ticks") else {}),
        }


def measure_tread_colliders(stage, paths, course, lane_y, *, lane_z=0.):
    """Read the enabled USD collision cubes used by the simulator's terrain contacts."""
    from pxr import Gf, UsdGeom, UsdPhysics

    transforms = UsdGeom.XformCache()
    widths, goings, pitches = [], [], []
    bounds = {}
    for box in course.boxes:
        name = box["name"]
        prim = stage.GetPrimAtPath(paths[name])
        if (not prim.IsValid() or not prim.IsA(UsdGeom.Cube) or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
            raise RuntimeError(f"Missing enabled stair collision cube at {paths[name]}")
        half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        xf = transforms.GetLocalToWorldTransform(prim)
        lo, hi = (np.asarray(xf.Transform(Gf.Vec3d(sign * half))) for sign in (-1, 1))
        center = np.asarray(box["pos"]) + np.array([0., lane_y, lane_z])
        radius = np.asarray(box["size"])
        if not (np.allclose(lo, center - radius, atol=COLLIDER_TOLERANCE_M, rtol=0)
                and np.allclose(hi, center + radius, atol=COLLIDER_TOLERANCE_M, rtol=0)):
            raise RuntimeError(f"Physical stair collider bounds differ from assigned geometry at {paths[name]}")
        bounds[name] = lo, hi
    vertical_steps = {}
    upper = UPPER if course.kind == "continuous" else LANDING
    down_start = UPPER if course.kind == "continuous" else course.approach_name
    for field, flight, start, end, sign in (
        ("ascent_rises_m", course.up_treads, course.approach_name, upper, 1),
        ("descent_drops_m", course.down_treads, down_start, LANDING, -1),
    ):
        vertical_steps[field] = []
        if not flight:
            continue
        edges = []
        tops = [bounds[start][1][2]]
        for name in flight:
            lo, hi = bounds[name]
            tops.append(hi[2])
            edges.append(float(lo[0]))
            goings.append(float(hi[0] - lo[0]))
            widths.append(float(hi[1] - lo[1]))
        steps = sign * np.diff(tops)
        if (not np.allclose(steps, course.rise_m, atol=COLLIDER_TOLERANCE_M, rtol=0)
                or abs(tops[-1] - bounds[end][1][2]) > COLLIDER_TOLERANCE_M):
            raise RuntimeError(f"Physical riser heights or landing transition differ from assigned {field}")
        vertical_steps[field] = steps.tolist()
        pitches.extend(np.diff(edges).tolist())
    return dict(source="enabled_usd_collision_cubes", tread_count=len(widths),
                **vertical_steps,
                tread_depth_range_m=[min(goings), max(goings)], width_range_m=[min(widths), max(widths)],
                adjacent_edge_spacing_range_m=[min(pitches), max(pitches)] if pitches else [])


def initial_batch(count, batch_index=0):
    """Cycle over 20 slots (8 up, 8 down, 4 continuous) without a height curriculum."""
    if count < 1 or batch_index < 0:
        raise ValueError("positive slot count and nonnegative batch index required")
    slots = [(kind, height) for height in LEGACY_HEIGHTS_M for kind in KINDS]
    slots.extend((kind, height) for height in LEGACY_HEIGHTS_M for kind in ("up", "down"))
    return [Course(*slots[(batch_index * count + i) % len(slots)]) for i in range(count)]


def geometry_batch(count, batch_index=0):
    """Cycle through the full direction, rise and going grid before reusing any cell."""
    if count < 1 or batch_index < 0:
        raise ValueError("positive slot count and nonnegative batch index required")
    grid = [(kind, rise, going) for going in TRAIN_GOINGS_M for rise in HEIGHTS_M for kind in KINDS]
    courses = []
    for index in range(batch_index * count, (batch_index + 1) * count):
        kind, rise, going = grid[index % len(grid)]
        courses.append(Course(kind, rise, going_m=going))
    return courses


@dataclass(frozen=True)
class Contact:
    """PhysX foot/terrain point contact and normal force in the accepted interval."""

    surface: str
    foot: int
    normal_n: float
    slip_m_s: float
    is_top: bool
    point_w: tuple[float, float, float] | None = None
    normal_w: tuple[float, float, float] | None = None
    separation_m: float | None = None


class OrderedSupports:
    """Online counterpart of the archived support replay's two possible lead-foot paths."""

    def __init__(self, count):
        self.arrived = np.zeros((count, 2), dtype=int)
        self.consecutive = np.zeros((count, 2), dtype=int)
        self.count = count
        self.levels = 0

    def update(self, contact_qualifies, tick):
        # A predecessor accepted at tick k cannot contribute to the next
        # level until k+1. Keep both alternate paths if both qualify.
        eligible = contact_qualifies.copy()
        previous = self.arrived[:-1, ::-1]
        eligible[1:] &= (previous > 0) & (previous < tick)
        self.consecutive = np.where(eligible, self.consecutive + 1, 0)
        newly_stable = (self.consecutive >= SUPPORT_STEPS) & (self.arrived == 0)
        self.arrived[newly_stable] = tick
        levels = int(self.arrived.any(axis=1).sum())
        gain = (levels - self.levels) / self.count
        self.levels = levels
        return gain


def terminal_reward(reason, elapsed_s, horizon_s):
    if reason == "complete":
        return {"finish": WEIGHTS["finish"]}
    return {"unfinished": WEIGHTS["unfinished"],
            "hazard": WEIGHTS["hazard"] if reason in HAZARDS else 0.,
            "time_s": WEIGHTS["time_s"] * max(0., horizon_s - elapsed_s)}


def load_weighted_speed(force, speed_force):
    return np.divide(speed_force, force, out=np.zeros_like(force), where=force > 0)


class CourseTracker:
    """Observe accepted physics only and consume one terminal event per episode."""

    def __init__(self, course, body_mass_kg, ankle_indices, gravity_m_s2=9.81):
        self.course = course
        self.reward_profile = reward_profile()
        self.reward_factors = self.reward_profile.split(",")
        self.weight = float(body_mass_kg) * float(gravity_m_s2)
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("positive simulated body weight required")
        self.threshold = MIN_SUPPORT_BODYWEIGHT * self.weight
        self.ankle_indices = np.asarray(ankle_indices, dtype=int)
        if self.ankle_indices.shape != (2, 2):
            raise ValueError("ankle_indices must be ((left_pitch,left_roll),(right_pitch,right_roll))")
        self.up = OrderedSupports(course.steps) if course.up_treads else None
        self.down = OrderedSupports(course.steps) if course.down_treads else None
        self.surfaces = {name: i for i, name in enumerate(course.surface_names)}
        self.treads = set(course.up_treads + course.down_treads)
        self.stable = None
        if getattr(course, "stable_support", False):
            from simulation.isaaclab.stair_stable_reward import StableProgress
            self.stable = StableProgress(course, self.weight)
        self.training_contact = None
        self.value_load = np.zeros(2)
        self.value_slip_speed = np.zeros(2)
        self.upper_support = np.zeros(2, dtype=int)
        self.upper_support_s = None
        self.crossing_s = None
        self.pending_descent_credit = 0.
        self.approach_max = 0.
        self.approach_origin = None
        self.previous_feet = None
        self.previous_contact = None
        self.swing_ticks = np.zeros(2, dtype=int)
        self.swing_origin = np.zeros(2)
        self.swing_supported = np.zeros(2, dtype=bool)
        self.last_landing_contact = np.full(2, -np.inf)
        self.landing_observed_ticks = 0
        self.landing_first_reached_s = None
        self.hold_steps = 0
        self.bilateral_hold_steps = 0
        self.legacy_hold_ticks = 0
        self.tick = 0
        self.outcome = None
        self.previous_vz = None
        self.landing_events = []
        self.active_down_landings = {}
        self.nonfoot_steps = 0
        self.backward_steps = 0
        self.nonfoot_max_steps = 0
        self.backward_max_steps = 0
        self.nonfoot_peak_n = 0.
        self.nonfoot_peaks_by_link = {}
        self.gait_violation = None
        self.forbidden_contact = None
        self.min_upright = None
        self.route_exit_observed = False
        self.guard_ticks = 0
        self.slip = LoadedFootSlip() if course.safe_finish else None

    @property
    def elapsed_s(self):
        return self.tick * PHYSICS_DT

    def velocity_command(self, root_xyz):
        """Use the benchmark's 1 s standing start and latched final-arrival stop."""
        if hasattr(self.course, "long_forward_ticks"):
            return self.course.velocity_command(root_xyz, accepted_tick=self.tick)
        if self.course.command_protocol == OPERATOR_CLOCK_PROTOCOL:
            return operator_clock_command(self.tick)
        permitted = self.elapsed_s >= self.course.command_start_s and self.landing_first_reached_s is None
        speed = self.course.speed_m_s if permitted else 0.
        return [speed, 0., 0.]

    def _collect_contacts(self, contacts):
        force = np.zeros((len(self.surfaces), 2))
        speed_force = np.zeros_like(force)
        foot_contact = np.zeros(2, dtype=bool)
        side_force = 0.
        for contact in contacts:
            if contact.normal_n <= 0:
                continue
            i, foot = self.surfaces[contact.surface], contact.foot
            foot_contact[foot] = True
            if contact.is_top:
                force[i, foot] += contact.normal_n
                speed_force[i, foot] += contact.normal_n * contact.slip_m_s
            elif contact.surface in self.treads:
                side_force += contact.normal_n
        return force, speed_force, foot_contact, side_force

    def _approach(self, feet, contacting, total_force, touchdown_force, moving):
        previous = feet if self.previous_feet is None else self.previous_feet
        was_contacting = contacting if self.previous_contact is None else self.previous_contact
        self.previous_feet = feet.copy()
        self.previous_contact = contacting.copy()
        if not moving:
            return 0.
        if self.approach_origin is None:
            self.approach_origin = previous[:, 0].copy()
        progress = self.approach_max
        for side in range(2):
            other = 1 - side
            if not contacting[side]:
                if was_contacting[side]:
                    self.swing_ticks[side] = 0
                    self.swing_origin[side] = previous[side, 0]
                    self.swing_supported[side] = True
                self.swing_ticks[side] += 1
                if self.swing_ticks[side] <= SWING_STEPS:
                    self.swing_supported[side] &= total_force[other] >= self.threshold
            else:
                if (not was_contacting[side] and self.swing_supported[side]
                        and self.swing_ticks[side] >= SWING_STEPS and touchdown_force[side] > 0
                        and previous[side, 0] - self.swing_origin[side] >= .05):
                    span = self.course.truth["start_x_m"] - self.approach_origin[side]
                    if span > 0:
                        progress = max(progress, float(np.clip((previous[side, 0] - self.approach_origin[side])
                                                               / span, 0., 1.)))
                self.swing_ticks[side] = 0
                self.swing_supported[side] = False
        credit = progress - self.approach_max
        self.approach_max = progress
        return credit

    def _flight_credit(self, order, names, force, speed_force):
        indices = [self.surfaces[name] for name in names]
        shaped = force[indices]
        weighted_speed = speed_force[indices]
        speed = load_weighted_speed(shaped, weighted_speed)
        return order.update((shaped >= self.threshold) & (speed <= MAX_SUPPORT_SLIP), self.tick)

    def _progress(self, force, speed_force, xyz):
        course = self.course
        prior_upper_support = self.upper_support_s is not None
        prior_up_complete = self.up is not None and self.up.levels == course.steps
        up_credit = down_credit = platform_credit = 0.
        if self.up is not None and self.crossing_s is None:
            up_credit = self._flight_credit(self.up, course.up_treads, force, speed_force)
        if course.kind == "continuous" and self.crossing_s is None and prior_up_complete:
            i = self.surfaces[UPPER]
            qualified = (force[i] >= self.threshold) & (
                load_weighted_speed(force[i], speed_force[i]) <= MAX_SUPPORT_SLIP
            )
            self.upper_support = np.where(qualified, self.upper_support + 1, 0)
            if self.upper_support_s is None and np.any(self.upper_support >= SUPPORT_STEPS):
                self.upper_support_s = self.elapsed_s
            if (prior_upper_support and self.up.levels == course.steps
                    and xyz[0] >= course.truth["descent_start_x_m"] and abs(xyz[1]) < course.half_width):
                self.crossing_s = self.elapsed_s
                platform_credit = 1.
        if self.down is not None and (course.kind == "down" or (prior_upper_support and prior_up_complete)):
            self.pending_descent_credit += self._flight_credit(
                self.down, course.down_treads, force, speed_force
            )
            if course.kind == "down" or self.crossing_s is not None:
                down_credit, self.pending_descent_credit = self.pending_descent_credit, 0.
        return up_credit + down_credit, platform_credit

    def _record_down_landings(self, force, speed_force, ankle_risk):
        if self.down is None:
            return
        names = (*self.course.down_treads, LANDING)
        current = {}
        for name in names:
            i = self.surfaces[name]
            for foot in np.flatnonzero(force[i] > 0):
                key = (name, int(foot))
                load = float(force[i, foot])
                slip = float(speed_force[i, foot] / load)
                event = self.active_down_landings.get(key)
                if event is None:
                    event = {"surface": name, "foot": int(foot), "time_s": self.elapsed_s,
                             "pre_landing_root_vz_m_s": self.previous_vz,
                             "touchdown_normal_n": load, "touchdown_slip_m_s": slip,
                             "peak_normal_n": load, "normal_impulse_ns": 0.,
                             "peak_slip_m_s": slip, "peak_ankle_risk": float(ankle_risk[foot])}
                    self.landing_events.append(event)
                event["peak_normal_n"] = max(event["peak_normal_n"], load)
                event["normal_impulse_ns"] += load * PHYSICS_DT
                event["peak_slip_m_s"] = max(event["peak_slip_m_s"], slip)
                event["peak_ankle_risk"] = max(event["peak_ankle_risk"], float(ankle_risk[foot]))
                current[key] = event
        self.active_down_landings = current

    def _finish(self, xyz, velocity, upright, landing_force, command, *, foot_only):
        supported = landing_force >= self.threshold
        self.last_landing_contact[supported] = self.elapsed_s
        recent_bilateral_contact = np.all(self.elapsed_s - self.last_landing_contact < .5)
        in_zone = (self.course.at_destination(xyz) and upright > .8
                   and xyz[2] > self.course.truth["landing_z_m"] + .5)
        zero_command = not np.any(command)
        stopped = in_zone and supported.all() and zero_command and foot_only and np.linalg.norm(velocity) <= .1
        holding_both_feet = np.all(landing_force > 0) and zero_command
        self.hold_steps = self.hold_steps + 1 if stopped else 0
        self.bilateral_hold_steps = self.bilateral_hold_steps + 1 if holding_both_feet else 0
        if self.tick % POLICY_STEPS == 0:
            arrived = in_zone and recent_bilateral_contact
            self.landing_observed_ticks = self.landing_observed_ticks + 1 if arrived else 0
            if self.landing_observed_ticks >= math.ceil(.25 / POLICY_DT) and self.landing_first_reached_s is None:
                self.landing_first_reached_s = self.elapsed_s
            legacy_stopped = in_zone and holding_both_feet and np.linalg.norm(velocity[:2]) <= .1
            self.legacy_hold_ticks = self.legacy_hold_ticks + 1 if legacy_stopped else 0
        if self.hold_steps < HOLD_STEPS:
            return None
        if self.up is not None and self.up.levels != self.course.steps:
            return "incomplete_ascent"
        if self.course.kind == "continuous" and self.crossing_s is None:
            return "incomplete_upper_crossing"
        if self.down is not None and self.down.levels != self.course.steps:
            return "incomplete_descent"
        return "complete"

    def _observe_gait(self, forward_velocity, forward_dot, nonfoot_load, nonfoot_by_link):
        # The straight course follows world +X. Use the sign of the torso's
        # horizontal forward component while actually advancing; no yaw-angle
        # tolerance or minimum motion speed is assumed.
        if (not math.isfinite(forward_dot) or not math.isfinite(forward_velocity)
                or not math.isfinite(nonfoot_load) or nonfoot_load < 0.):
            raise ValueError("Invalid accepted heading or measured non-foot load")
        for name, value in nonfoot_by_link.items():
            if not math.isfinite(value) or value < 0.:
                raise ValueError(f"Invalid accepted non-foot load at {name}")
            self.nonfoot_peaks_by_link[name] = max(self.nonfoot_peaks_by_link.get(name, 0.), float(value))
        self.nonfoot_peak_n = max(self.nonfoot_peak_n, float(nonfoot_load))
        self.nonfoot_steps = self.nonfoot_steps + 1 if nonfoot_load >= self.threshold else 0
        self.backward_steps = self.backward_steps + 1 if forward_dot < 0. and forward_velocity > 0. else 0
        self.nonfoot_max_steps = max(self.nonfoot_max_steps, self.nonfoot_steps)
        self.backward_max_steps = max(self.backward_max_steps, self.backward_steps)
        if max(self.nonfoot_steps, self.backward_steps) < SUPPORT_STEPS:
            return None
        cause = "nonfoot_support" if self.nonfoot_steps >= SUPPORT_STEPS else "backward_facing"
        self.gait_violation = dict(cause=cause, time_s=self.elapsed_s, accepted_tick=self.tick,
                                   nonfoot_upward_load_n=float(nonfoot_load),
                                   nonfoot_support_by_link={k: float(v) for k, v in nonfoot_by_link.items()},
                                   heading_forward_x=float(forward_dot), forward_velocity_m_s=float(forward_velocity))
        return cause

    def step(self, root_xyz, root_linear_velocity, upright, contacts, joint_risk,
             clip_fraction, velocity_command, *, foot_xyz, heading_forward_x,
             nonfoot_upward_load_n, nonfoot_impact, nonfoot_support_by_link=None, yaw_rate=0.):
        """Consume one accepted 2 ms interval. No candidate rejection may call this method."""
        if self.outcome is not None:
            raise RuntimeError("episode has already terminated")
        root_xyz = np.asarray(root_xyz)
        foot_xyz = np.asarray(foot_xyz)
        risk = np.clip(joint_risk, 0., 1.)
        force, speed_force, contacting, side_force = self._collect_contacts(contacts)
        self.tick += 1
        if not math.isfinite(upright) or not np.isfinite(foot_xyz).all() or not np.isfinite(root_xyz).all():
            raise ValueError("Nonfinite accepted pose in course guard")
        if nonfoot_upward_load_n > 0 and nonfoot_impact is None:
            raise ValueError("Loaded non-foot terrain contact missing its collision witness")
        self.guard_ticks += 1
        self.min_upright = float(upright) if self.min_upright is None else min(self.min_upright, float(upright))
        gait_reason = self._observe_gait(root_linear_velocity[0], heading_forward_x, nonfoot_upward_load_n,
                                         nonfoot_support_by_link or {})
        impact = nonfoot_impact
        collision = "body_collision" if impact is not None else None
        for contact in contacts:
            if (not contact.is_top and contact.normal_n > 0.
                    and (impact is None or contact.normal_n > impact["normal_n"])):
                impact = dict(link=FOOT_NAMES[contact.foot], surface=contact.surface, normal_n=contact.normal_n,
                              point_w=contact.point_w, normal_w=contact.normal_w, separation_m=contact.separation_m)
                collision = "foot_side_collision"
        if impact is not None:
            self.forbidden_contact = dict(cause=collision, accepted_tick=self.tick, time_s=self.elapsed_s, **impact)
            if nonfoot_impact is not None and collision == "foot_side_collision":
                self.forbidden_contact["simultaneous_body_contact"] = nonfoot_impact
        load = force.sum(axis=0)
        weighted_speed = speed_force.sum(axis=0)
        foot_slip = load_weighted_speed(load, weighted_speed)
        self.value_load, self.value_slip_speed = load, foot_slip
        slip_violation = self.slip.observe(self.tick, load, weighted_speed, self.threshold) if self.slip else None
        ankle_risk = risk[self.ankle_indices].max(axis=1)
        course_force = force.copy()
        course_force[self.surfaces[FLOOR]] = 0.
        course_force[self.surfaces[self.course.approach_name]] = 0.
        touchdown_force = load
        swing_support_force = load
        if self.course.kind == "continuous":
            approach_surfaces = [self.surfaces[name] for name in (self.course.approach_name, self.course.up_treads[0])]
            touchdown_force = swing_support_force = force[approach_surfaces].sum(axis=0)
        relevant_ankle_force = load
        if "all-support-ankle-v1" not in self.reward_factors and self.course.kind == "down":
            relevant_ankle_force = force[self.surfaces[self.course.approach_name]]
        elif "all-support-ankle-v1" not in self.reward_factors and self.course.kind == "up":
            relevant_ankle_force = force[self.surfaces[self.course.up_treads[0]]]
            if self.course.steps == 1:
                relevant_ankle_force = relevant_ankle_force + force[self.surfaces[LANDING]]
        exit_course = (not self.course.inside(root_xyz) or any(not self.course.inside(foot) for foot in foot_xyz)
                       or force[self.surfaces[FLOOR]].any())
        self.route_exit_observed = bool(exit_course)
        fall = root_xyz[2] < self.course.support_height(root_xyz) + .40 or upright < .50
        self._record_down_landings(force, speed_force, ankle_risk)
        self.previous_vz = float(root_linear_velocity[2])
        raw_terms = {
            "side_impulse_bws": side_force * PHYSICS_DT / self.weight,
            "loaded_slip_m": np.where(load >= self.threshold, foot_slip, 0.).sum() * PHYSICS_DT,
            "over_bodyweight_s": np.maximum(course_force.sum(axis=0) / self.weight - 1., 0.).sum() * PHYSICS_DT,
            "clip_s": np.clip(clip_fraction, 0., 1.).mean() * PHYSICS_DT,
            "joint_risk_s": risk.max() * PHYSICS_DT,
            "support_ankle_risk_s": np.where(relevant_ankle_force >= self.threshold, ankle_risk, 0.).max() * PHYSICS_DT,
            "time_s": PHYSICS_DT,
        }
        suppressed_slip = False
        response = self.training_contact
        deferred, forced_reason = False, None
        if isinstance(response, ContactResponse):
            deferred, forced_reason = response.observe_tick(
                self.tick, contacts, nonfoot_impact is not None, slip_violation, self.slip)
            if deferred:
                collision, suppressed_slip = None, True
            elif forced_reason == "loaded_foot_slip":
                collision = None
        elif self.training_contact is not None:
            soft_side, suppressed_slip, lateral = self.training_contact.observe(
                self.tick, contacts, nonfoot_impact is not None, slip_violation)
            if soft_side and collision == "foot_side_collision":
                raw_terms["side_impulse_bws"] = max(raw_terms["side_impulse_bws"], lateral * PHYSICS_DT / self.weight)
                collision = None
        if forced_reason == "body_collision":
            reason = forced_reason
        elif collision:
            reason = collision
        elif exit_course:
            reason = "course_exit"
        elif fall:
            reason = "fall"
        elif upright < MIN_UPRIGHT:
            reason = "loss_of_balance"
        elif gait_reason:
            reason = gait_reason
        elif forced_reason:
            reason = forced_reason
        elif slip_violation and not suppressed_slip:
            reason = "loaded_foot_slip"
        else:
            raw_terms["approach"] = self._approach(
                foot_xyz, contacting, swing_support_force, touchdown_force, velocity_command[0] > 0
            )
            raw_terms["support"], raw_terms["platform"] = self._progress(force, speed_force, root_xyz)
            reason = self._finish(root_xyz, root_linear_velocity, upright,
                                  force[self.surfaces[LANDING]], velocity_command,
                                  foot_only=nonfoot_upward_load_n < self.threshold)
            if reason is None and self.elapsed_s >= self.course.horizon_s:
                reason = "deadline"
        if self.training_contact is not None and self.training_contact.strict_witness:
            if reason in ("complete", "deadline", "incomplete_ascent", "incomplete_descent", "incomplete_upper_crossing"):
                reason = None if deferred else self.training_contact.strict_witness["cause"]
        if self.stable is not None:
            terms = self.stable.rewards(self, contacts, raw_terms, reason, deferred, root_xyz, root_linear_velocity,
                                        velocity_command, yaw_rate, force[self.surfaces[LANDING]])
        else:
            terms = {name: float(raw_terms.get(name, 0.)) * weight for name, weight in self.course.reward_weights.items()}
        if deferred and self.stable is None:
            for name in ("approach", "support", "platform"):
                terms[name] = 0.
            terms["contact_response_s"] = -response.cost_per_s * PHYSICS_DT
        if reason is not None:
            for name, value in self.terminate(reason).items():
                terms[name] += value
        return terms, reason

    def terminate(self, reason):
        """Credit the action that caused a terminal event, including a rejected candidate."""
        if self.outcome is not None:
            raise RuntimeError("episode has already terminated")
        if reason == "complete" and self.training_contact is not None and self.training_contact.strict_witness:
            reason = self.training_contact.strict_witness["cause"]
        self.outcome = reason
        if self.stable is not None:
            return self.stable.terminal(reason, HAZARDS)
        terms = terminal_reward(reason, self.elapsed_s, self.course.horizon_s)
        if reason in ("deadline", "entry_reacquisition_failed") and "deadline-v1" in self.reward_factors:
            terms["hazard"] = WEIGHTS["hazard"]
        return terms

    def report(self):
        def ticks_to_time(ticks):
            return [[int(t) * PHYSICS_DT if t else None for t in level] for level in ticks]

        return {
            **({"max_step_reached": self.stable.level} if self.stable is not None else {}),
            "outcome": self.outcome, "accepted_steps": self.tick, "accepted_time_s": self.elapsed_s,
            "gait_rule_id": self.course.gait_rule_id, "gait_checked_ticks": self.tick, "gait_violation": self.gait_violation,
            **(self.slip.report() if self.slip else {}),
            "contact_balance_route_checked_ticks": self.guard_ticks, "min_torso_upright": self.min_upright,
            **({"training_contact_profile": self.training_contact.mode,
                "strict_first_contact_violation": self.training_contact.strict_witness} if self.training_contact else {}),
            **(self.training_contact.report() if isinstance(self.training_contact, ContactResponse) else {}),
            "forbidden_contact": self.forbidden_contact, "route_exit_observed": self.route_exit_observed,
            "nonfoot_peak_upward_load_n": self.nonfoot_peak_n,
            "nonfoot_peak_upward_load_by_link_n": dict(self.nonfoot_peaks_by_link),
            "nonfoot_max_sustained_s": self.nonfoot_max_steps * PHYSICS_DT,
            "backward_max_progressing_s": self.backward_max_steps * PHYSICS_DT,
            "support_threshold_n": self.threshold, "ascent_levels": self.up.levels if self.up else 0,
            "descent_levels": self.down.levels if self.down else 0,
            "ascent_support_times_s": ticks_to_time(self.up.arrived) if self.up else [],
            "descent_support_times_s": ticks_to_time(self.down.arrived) if self.down else [],
            "upper_support_s": self.upper_support_s, "upper_crossed_s": self.crossing_s,
            "landing_first_reached_s": self.landing_first_reached_s, "stopped_s": self.hold_steps * PHYSICS_DT,
            "bilateral_stop_contact_s": self.bilateral_hold_steps * PHYSICS_DT,
            "legacy_50hz_stopped_s": self.legacy_hold_ticks * POLICY_DT,
            "down_landing_events": self.landing_events,
        }
