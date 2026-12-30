# Author: Codex (IIC)
"""Parallel guarded G1 stair courses in one Isaac Lab simulation scene."""
from collections import defaultdict
from dataclasses import asdict
import re

import numpy as np
from pxr import PhysxSchema, UsdGeom, UsdPhysics
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.utils.math import convert_quat, quat_apply_inverse, quat_mul
from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG

from simulation.isaaclab.stair_contact_motion import ContactMotion, configured_estimator
from simulation.isaaclab.stair_contacts import (
    FOOT_NAMES, MIN_TOP_NORMAL_Z, check_contact_buffer, check_contact_view, enable_cpu_contact_reports,
    peak_body_contact,
    terrain_collision_inventory, terrain_contact_links, torso_forward_projection, upward_normal_load,
)
from simulation.isaaclab.stair_course import Contact, CourseTracker
from simulation.isaaclab.stair_domain import StairDomain, domain_profile, prepare_friction
from simulation.isaaclab.stair_dynamics import configured_reset_profile, training_armature_profile
from simulation.isaaclab.stair_sole_geometry import read_sole_shapes, sole_lower_z, sole_tensors
from simulation.isaaclab.stair_contact_curriculum import apply_training_response_cost
from simulation.isaaclab.stair_env import DT, POLICY_TICKS, spawn_course
from simulation.isaaclab.stair_policy import JointControl, POLICY_HZ


ENV_ROOT = "/World/StairVector"
PARKED_X_M = -20.0


def robot_path(index):
    return f"{ENV_ROOT}/env_{index:03d}/Robot"


def isolate_collisions(stage, scene_path, count):
    """Give each robot collision access only to its own terrain and robot."""
    # Match Isaac's standard inverted environment collision filter, with our
    # terrain and articulation stored under separate existing stage paths.
    scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(scene_path))
    scene.CreateInvertCollisionGroupFilterAttr().Set(True)
    for index in range(count):
        path = f"{ENV_ROOT}/CollisionGroup{index:03d}"
        group = UsdPhysics.CollisionGroup.Define(stage, path)
        colliders = group.GetCollidersCollectionAPI()
        colliders.CreateExpansionRuleAttr().Set("expandPrims")
        colliders.CreateIncludesRel().SetTargets([robot_path(index), f"/World/Course{index}"])
        group.CreateFilteredGroupsRel().SetTargets([path])


class StairVectorEnv:
    """Lockstep active episodes, individual terminals, and independent lane isolation."""

    def __init__(self, courses, cfg, usd, device, *, camera_factory=None, tracker_factory=CourseTracker):
        if not courses:
            raise ValueError("Require at least one course for the shared scene")
        from simulation.isaaclab.stair_sequential import SequentialTracker
        self.sequential = tracker_factory is SequentialTracker
        self.slip_estimator = configured_estimator()
        self.tracker_factory = tracker_factory
        self.courses = tuple(courses)
        self.count = len(courses)
        self.robot_prim_path = robot_path(0)
        self.cfg = cfg
        self.device = torch.device(device)
        sim_cfg = sim_utils.SimulationCfg(
            dt=DT, device=device, render_interval=POLICY_TICKS,
            render=sim_utils.RenderCfg(antialiasing_mode="Off"),
        )
        self.sim = sim_utils.SimulationContext(sim_cfg)
        enable_cpu_contact_reports(self.sim)
        from omni.usd import get_context

        stage = get_context().get_stage()
        self.stage = stage
        self.sole_shapes = None
        for index in range(self.count):
            UsdGeom.Xform.Define(stage, robot_path(index).rsplit("/", 1)[0])
        layouts = [spawn_course(index, course) for index, course in enumerate(courses)]
        dr = domain_profile()
        materials = prepare_friction(stage, layouts) if "terrain-friction-v1" in dr.split(",") else []
        self.lanes = np.asarray([lane for lane, _ in layouts], dtype=np.float32)
        self.lanes_t = torch.as_tensor(self.lanes, device=self.device)
        self.lane_z = np.asarray([c.collider_geometry.get("lane_world_z_m", 0.) for c in courses], dtype=np.float32)
        self.elevated = bool(np.any(self.lane_z))
        self.lane_z_t = torch.as_tensor(self.lane_z, device=self.device)
        robot_cfg = UNITREE_G1_29DOF_CFG.replace(prim_path=f"{ENV_ROOT}/env_.*/Robot")
        robot_cfg.spawn = robot_cfg.spawn.replace(usd_path=str(usd), activate_contact_sensors=True)
        # Copy the validated explicit-PD setup: no gain from a hidden drive.
        robot_cfg.actuators = {name: item.replace(stiffness=0., damping=0.)
                               for name, item in robot_cfg.actuators.items()}
        if self.sequential:
            # The generic 29-DoF preset groups parallel ankles/waist and arms at
            # 25 Nm. The Stair release and joint-side contract specify 50 Nm on
            # the parallel joints, while the EDU knees are limited to 120 Nm.
            from simulation.isaaclab.stair_policy import _contract_rows
            contract = _contract_rows()
            for actuator in robot_cfg.actuators.values():
                actuator.effort_limit_sim = {
                    joint: float(row["max_torque_nm"]) for joint, row in contract.items()
                    if any(re.fullmatch(pattern, joint) for pattern in actuator.joint_names_expr)
                }
        self.robot = Articulation(robot_cfg)
        isolate_collisions(stage, sim_cfg.physics_prim_path, self.count)
        self.camera = None if camera_factory is None else camera_factory(cfg["scene"]["camera"], self.count, device)
        if self.camera is not None:
            self.camera.lane_z = self.lane_z_t if self.elevated else None
        self.sim.reset()
        self.robot.update(DT)
        self.view = self.robot.root_physx_view
        actual = list(self.view.prim_paths)
        expected = [robot_path(index) for index in range(self.count)]
        if len(actual) != self.count or any(a != e and not a.startswith(e + "/") for a, e in zip(actual, expected)):
            raise RuntimeError(f"Unexpected PhysX lane ordering: {actual!r}")
        self.indices = torch.arange(self.count, device=self.device, dtype=torch.long)
        self.joints = JointControl(cfg, self.robot, device)
        if self.sequential:
            from simulation.isaaclab.stair_sequential import urdf_position_bounds
            self.position_trip_bounds = urdf_position_bounds(self.joints.names, self.device)
            cap = self.joints.torque.new_tensor([float(contract[n]["max_torque_nm"]) for n in self.joints.names])
            torch.testing.assert_close(self.joints.torque, cap, rtol=0, atol=0)
            actual = self.view.get_dof_max_forces().to(cap.device)
            torch.testing.assert_close(actual, cap.expand_as(actual), rtol=0, atol=0)
        self.nominal_armature = self.joints.dynamics["armature"]
        self.training_armature = training_armature_profile()
        if any(torch.count_nonzero(getter()).item() for getter in
               (self.view.get_dof_stiffnesses, self.view.get_dof_dampings)):
            raise RuntimeError("Unexpected implicit joint drive in the shared scene")
        for name in ("joint_armature", "joint_pos_limits", "joint_vel_limits", "joint_effort_limits"):
            values = getattr(self.robot.data, name)
            if not torch.equal(values, values[:1].expand_as(values)):
                raise RuntimeError(f"PhysX lane does not share the validated {name} contract")
        self.gravity_flags = self.view.get_disable_gravities().clone()
        self.gravity_indices = self.indices.to(self.gravity_flags.device)
        self.all_masses = self.view.get_masses().sum(dim=1).cpu().numpy()
        self.torso = self.robot.body_names.index("torso_link")
        self.feet = [self.robot.body_names.index(name) for name in FOOT_NAMES]
        self.ankles = tuple(tuple(self.robot.joint_names.index(f"{side}_ankle_{axis}_joint")
                                  for axis in ("pitch", "roll")) for side in ("left", "right"))
        self.terrain_collision_inventory = terrain_collision_inventory(stage, self.robot_prim_path, self.robot.body_names)
        for index in range(1, self.count):
            if terrain_collision_inventory(stage, robot_path(index), self.robot.body_names) != self.terrain_collision_inventory:
                raise RuntimeError(f"Different robot collision inventory in terrain lane {index}")
        self.excluded_foot_links = FOOT_NAMES
        self.terrain_sensor_links = terrain_contact_links(self.terrain_collision_inventory)
        self.contact_views = self._make_contact_views(layouts)
        self.domain = None if dr == "off" else StairDomain(self, dr, materials)

    def _make_contact_views(self, layouts):
        groups = defaultdict(list)
        for index, (_, paths) in enumerate(layouts):
            groups[tuple(paths)].append(index)
        views = []
        for surfaces, indices in groups.items():
            sensors = [f"{robot_path(index)}/{name}" for index in indices for name in self.terrain_sensor_links]
            filters = [list(layouts[index][1].values()) for index in indices for _ in self.terrain_sensor_links]
            view = self.sim.physics_sim_view.create_rigid_contact_view(
                sensors, filters, max_contact_data_count=256 * len(indices)
            )
            check_contact_view(view, sensors, len(surfaces))
            views.append((surfaces, indices, view))
        return views

    def _read_state(self):
        data = self.robot.data
        state = dict(
            root=data.root_state_w.clone(),
            q=data.joint_pos.clone(),
            dq=data.joint_vel.clone(),
            torso_pose=data.body_link_pose_w[:, self.torso].clone(),
            torso_vel=data.body_link_vel_w[:, self.torso].clone(),
            foot_pose=data.body_link_pose_w[:, self.feet].clone(),
            foot_vel=data.body_link_vel_w[:, self.feet].clone(),
            torque=self.view.get_dof_actuation_forces().clone(),
        )

        if self.elevated:
            state["root"][:, 2] -= self.lane_z_t
            state["torso_pose"][:, 2] -= self.lane_z_t
            state["foot_pose"][:, :, 2] -= self.lane_z_t[:, None]
        return state

    def _write_state(self, root, q, dq, efforts, ids=None):
        if self.elevated:
            root = root.clone()
            root[:, 2] += self.lane_z_t if ids is None else self.lane_z_t[ids]
        self.robot.write_root_state_to_sim(root, env_ids=ids)
        self.robot.write_joint_state_to_sim(q, dq, env_ids=ids)
        self.view.set_dof_actuation_forces(efforts.contiguous(), self.indices if ids is None else ids)
        self.sim.forward()
        self.robot.update(0.)

    def _reject_restore(self, before, ids):
        # Tensor setters take full-sized efforts even when selecting rows.
        self._write_state(before["root"][ids], before["q"][ids], before["dq"][ids], before["torque"], ids)
        root = self.view.get_root_transforms()[ids]
        if getattr(self, "elevated", False):
            root[:, 2] -= self.lane_z_t[ids]
        readback = dict(
            root=torch.cat((root[:, :3], convert_quat(root[:, 3:], to="wxyz"),
                            self.view.get_root_velocities()[ids]), dim=1),
            q=self.view.get_dof_positions()[ids], dq=self.view.get_dof_velocities()[ids],
            torque=self.view.get_dof_actuation_forces()[ids],
        )
        errors = torch.stack([(before[k][ids] - v).abs().amax(dim=1) for k, v in readback.items()], dim=1)
        errors = errors.cpu().numpy()
        if not np.isfinite(errors).all() or errors.max() > 1e-5:
            # At distant lane origins one float32 position increment exceeds 1e-5 m.
            # Limit that allowance to adjacent representable world positions.
            expected = before["root"][ids]
            observed = readback["root"]
            position = expected[:, :3]
            measured = observed[:, :3]
            position_ok = ((position - measured).abs() <= 1e-5) | (torch.nextafter(position, measured) == measured)
            if (not np.isfinite(errors).all() or errors[:, 1:].max() > 1e-5 or not position_ok.all()
                    or (expected[:, 3:] - observed[:, 3:]).abs().max() > 1e-5):
                raise RuntimeError(f"Parallel terminal state restoration failed for lanes {ids.tolist()}: "
                                   f"max errors {errors.tolist()}, root deltas {(observed - expected).tolist()}")
        return [dict(zip(readback, row.tolist())) for row in errors]

    def _park(self, ids):
        """Remove completed actors from the physical neighborhoods of all courses."""
        gravity_ids = ids.to(self.gravity_flags.device)
        gravity = self.view.get_disable_gravities().clone()
        gravity[gravity_ids] = 1
        self.view.set_disable_gravities(gravity, gravity_ids)
        root = self.robot.data.default_root_state[ids].clone()
        root[:, 0] = PARKED_X_M
        root[:, 1] = self.lanes_t[ids]
        root[:, 2] = 3.
        root[:, 7:] = 0.
        q = self.joints.q_default.expand(len(ids), -1)
        efforts = self.view.get_dof_actuation_forces().clone()
        efforts[ids] = 0.
        self._write_state(root, q, torch.zeros_like(q), efforts, ids)

    def _invalid(self, candidate):
        q, dq, torque = candidate["q"], candidate["dq"], candidate["torque"]
        all_state = torch.cat([v.reshape(self.count, -1) for v in candidate.values()], dim=1)
        if self.sequential:
            if not torch.isfinite(all_state[self.active_t]).all():
                raise FloatingPointError("Nonfinite simulator state")
            from simulation.isaaclab.stair_sequential import hardware_trip
            counts, self.tripped = hardware_trip(q, dq, torque, self.position_trip_bounds,
                                                 self.joints.speed, self.joints.torque, self.excess)
            if self.tick:  # Reset observations are not elapsed physics ticks.
                self.excess = counts
            return self.tripped.any(dim=(0, 2))
        out_of_bounds = ((q < self.joints.lower) | (q > self.joints.upper)
                         | (dq.abs() > self.joints.speed) | (torque.abs() > self.joints.torque)).any(dim=1)
        return out_of_bounds | ~torch.isfinite(all_state).all(dim=1)

    def reset(self, *, reset_profile=None, reset_deltas=None, training_domain=None, training_armature=False):
        if training_domain is not None and self.domain is None:
            raise ValueError("A domain sampling identity was supplied to a nominal simulator")
        domain_receipt = None
        if self.sequential:
            self.entry_offsets = self.lanes_t.new_zeros(self.count, 3) if reset_deltas is None else (
                self.lanes_t.new_tensor([[d[k] for k in ("x_m", "y_m", "yaw_rad")] for d in reset_deltas]))
            self.excess = torch.zeros((3, self.count, 29), dtype=torch.int32, device=self.device)
            if training_domain is None:
                training_domain = self.evaluation_identity
        self.dense_signal = None
        self.response_guards = []
        if self.domain is not None:
            reset_deltas, domain_receipt = self.domain.reset(training_domain, reset_deltas)
        reset_profile = configured_reset_profile(reset_profile)
        if reset_profile != "release" and self.sole_shapes is None:
            self.sole_shapes = sole_tensors(self.stage, self.robot_prim_path, self.lanes_t)
        self.command_source = None
        self.tick = 0
        self.active = np.ones(self.count, dtype=bool)
        self.active_t = torch.ones(self.count, dtype=torch.bool, device=self.device)
        self.accepted_ticks = np.zeros(self.count, dtype=np.int64)
        self.terminations = [None] * self.count
        if getattr(self, "measure_route_errors", False):
            self.route_error_sums = np.zeros((self.count, 2), dtype=float)
        self.trackers = [self.tracker_factory(course, mass, self.ankles)
                         for course, mass in zip(self.courses, self.all_masses)]
        self.view.set_disable_gravities(self.gravity_flags, self.gravity_indices)
        self.robot.reset()
        if self.training_armature != "off":
            target = "release" if training_armature else self.nominal_armature
            self.joints.set_armature(self.robot, target, write=target != self.joints.dynamics["armature"])
        if self.camera is not None:
            self.camera.reset()
        root = self.robot.data.default_root_state.clone()
        root[:, 1] = self.lanes_t
        q = (self.robot.data.default_joint_pos if reset_profile == "unitree_grounded"
             else self.joints.q_default.expand(self.count, -1))
        zeros = torch.zeros_like(q)
        self._write_state(root, q, zeros, zeros)
        floors = root.new_tensor([course.spawn_floor_z for course in self.courses])
        if reset_profile == "release":
            origin = self.cfg["scene"]["robot"]["init_state"]["pos"][2]
            height = root.new_tensor([origin + course.spawn_floor_z for course in self.courses])
            observed = self.view.get_link_transforms()[:, self.torso, 2]
        else:
            height = floors
            foot_pose = self.robot.data.body_link_pose_w[:, self.feet]
            observed = sole_lower_z(foot_pose, self.sole_shapes).amin(dim=1)
        if self.elevated:
            observed = observed - self.lane_z_t
        root[:, 2] += height - observed
        self._write_state(root, q, zeros, zeros)
        self.state = self._read_state()
        if self.sequential:
            self.reset_root = root.clone()
            self.reset_joints = q.clone()
            self.reset_torso_xy = self.state["torso_pose"][:, :2].clone()
            self.zero_efforts = torch.zeros_like(q)
        baseline = None
        self.reset_roundoff_correction = None
        if reset_deltas is not None:
            baseline = self._reset_pose_delta(root, q, zeros, reset_deltas)
        measured = self.state["torso_pose"][:, 2]
        clearance = None
        if reset_profile != "release":
            sole = sole_lower_z(self.state["foot_pose"], self.sole_shapes)
            measured = sole.amin(dim=1)
            clearance = (sole - floors[:, None]).tolist()
        if self._invalid(self.state).any():
            raise RuntimeError("Invalid live joint state at reset")
        height_error = (measured - height).abs()
        height_tolerance = torch.full_like(height_error, 1e-5)
        if self.sequential and self.elevated:
            # Root placement and link FK each round once in world coordinates.
            world_z = (height + self.lane_z_t).abs()
            ulp = torch.nextafter(world_z, torch.full_like(world_z, torch.inf)) - world_z
            height_tolerance = torch.maximum(height_tolerance, 2 * ulp)
        if (height_error > height_tolerance).any():
            raise RuntimeError(f"Invalid live reset height: max error {height_error.max().item()} m")
        self.reset_metadata = dict(
            profile=reset_profile, dynamics=self.joints.dynamics.copy(), support_height_m=floors.tolist(),
            torso_height_m=self.state["torso_pose"][:, 2].tolist(),
            sole_clearance_m=clearance,
            enabled_sole_shapes=None if clearance is None else [len(foot) for foot in self.sole_shapes],
            baseline_torso_xy_yaw=baseline, reset_deltas=reset_deltas,
            first_riser_distance_from_torso_m=[
                course.truth["start_x_m"] - x for course, x in zip(self.courses, self.state["torso_pose"][:, 0].tolist())
            ],
        )
        if self.reset_roundoff_correction is not None:
            self.reset_metadata["reset_roundoff_correction"] = self.reset_roundoff_correction
        if domain_receipt is not None:
            self.reset_metadata["domain_randomization"] = domain_receipt
        if self.sequential:
            self.episode_root = self.state["root"].clone()
        self.previous_target = self.state["q"].clone()
        self.engine_start = self.sim.current_time_step_index
        return self.state

    def place_reset_lanes(self, ids):
        """Move a terminated row out of its terminal state during the remainder of the hold."""
        q = self.reset_joints[ids]
        self._write_state(self.episode_root[ids], q, torch.zeros_like(q), self.zero_efforts, ids)

    def reset_lanes(self, ids):
        """Start only these episodes at the policy boundary, with fresh physics and entry draws."""
        slots = ids.cpu().numpy()
        delta = self.entry_offsets[ids].clone()
        if self.domain is not None:
            sample = self.domain.reset_lanes(slots)
            if sample is not None:
                delta[:, 1:] += sample
        self.robot.reset(ids)
        root = self.reset_root[ids].clone()
        q = self.reset_joints[ids]
        zeros = torch.zeros_like(q)
        # Same measured-torso pivot as the full reset. A root yaw alone moves the torso in XY.
        half = delta[:, 2] / 2
        zero = torch.zeros_like(half)
        turn = torch.stack((half.cos(), zero, zero, half.sin()), dim=1)
        root[:, 3:7] = quat_mul(turn, root[:, 3:7])
        self._write_state(root, q, zeros, self.zero_efforts, ids)
        root[:, :2] += self.reset_torso_xy[ids] + delta[:, :2] - self.robot.data.body_link_pose_w[ids, self.torso, :2]
        self._write_state(root, q, zeros, self.zero_efforts, ids)
        self.episode_root[ids] = root
        self.excess[:, ids] = 0
        self.previous_target[ids] = q
        self.active_t[ids] = True
        self.active[slots] = True
        self.accepted_ticks[slots] = 0
        self.state = self._read_state()
        return torch.as_tensor(self.all_masses[slots], device=self.device)

    def _reset_pose_delta(self, root, q, zeros, reset_deltas):
        """Apply horizontal pose offsets about the measured release torso."""
        deltas = root.new_tensor([[row[name] for name in ("x_m", "y_m", "yaw_rad")] for row in reset_deltas])
        if deltas.shape != (self.count, 3) or not torch.isfinite(deltas).all():
            raise ValueError("One finite (x, y, yaw) reset delta is required per lane")
        from simulation.isaaclab.stair_reset_readback import WAIST_CHAIN, check_reset
        initial = self.state
        base = initial["torso_pose"]
        ref_slot = int(np.abs(self.lanes).argmin())
        chain = [self.robot.body_names.index(name) for name in WAIST_CHAIN]
        reference = self.robot.data.body_link_pose_w[ref_slot,chain,:2].clone()
        w, x, y, z = base[:, 3:].unbind(dim=1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        baseline = torch.column_stack((base[:, :2], yaw))
        half_turn = deltas[:, 2] / 2
        zero = torch.zeros_like(half_turn)
        turn = torch.stack((half_turn.cos(), zero, zero, half_turn.sin()), dim=1)
        root[:, 3:7] = quat_mul(turn, root[:, 3:7])
        self._write_state(root, q, zeros, zeros)
        turned_state = self._read_state()
        turned = turned_state["torso_pose"]
        root[:, :2] += baseline[:, :2] + deltas[:, :2] - turned[:, :2]
        self._write_state(root, q, zeros, zeros)
        self.state = self._read_state()
        self.reset_roundoff_correction = check_reset(self, root, q, zeros, baseline, deltas,
                                                     (initial, turned_state, ref_slot, chain, reference))
        return baseline.cpu().tolist()

    def observe(self, command=None):
        if self.tick % POLICY_TICKS:
            raise RuntimeError("Policy observation requested between control boundaries")
        state = self.state
        quat = state["torso_pose"][:, 3:]
        gravity = quat_apply_inverse(quat, quat.new_tensor((0., 0., -1.)).expand(self.count, -1))
        angular = quat_apply_inverse(quat, state["torso_vel"][:, 3:])
        if command is None:
            if self.command_source is None:
                command = state["q"].new_tensor([tracker.velocity_command(None) if active else (0., 0., 0.)
                                                 for active, tracker in zip(self.active, self.trackers)])
            else:
                command = self.command_source.command(self, gravity, angular)
        q = ((state["q"] - self.joints.q_default) * self.joints.sign)[:, self.joints.inverse_mapping]
        dq = (state["dq"] * self.joints.sign)[:, self.joints.inverse_mapping]
        return dict(angular=angular, gravity=gravity, command=command, q_rel=q, dq=dq)

    def _targets(self, raw_action):
        if raw_action.shape != (self.count, 29) or not torch.isfinite(raw_action[self.active_t]).all():
            raise ValueError("Expected 29 finite raw actions per active lane")
        raw_action = torch.where(self.active_t[:, None], raw_action, 0.)
        joint = self.joints
        mapped = joint.q_default + joint.scale * raw_action[:, joint.mapping] * joint.sign
        position = mapped.clamp(joint.lower, joint.upper)
        if self.sequential:
            self.old_target = self.previous_target
            self.delay_ticks = torch.randint(11, (self.count, 1), device=self.device)
        actual = position if self.sequential else joint.limit_target(position, self.previous_target)
        self.previous_target = torch.where(self.active_t[:, None], actual, self.previous_target)
        return dict(mapped_target=mapped, position_target=position, applied_target=self.previous_target)

    def _substep_data(self, before, candidate):
        risk = self.joints.joint_risk(candidate["q"], candidate["dq"])
        quat = candidate["torso_pose"][:, 3:]
        upright = 1. - 2. * quat[:, 1:3].square().sum(dim=1, keepdim=True)
        state_fields = dict(
            invalid=self._invalid(candidate)[:, None], torso_xyz=candidate["torso_pose"][:, :3],
            yaw_rate=candidate["torso_vel"][:, 5:6], torso_vel=candidate["torso_vel"][:, :3], foot_pose=candidate["foot_pose"].flatten(1), foot_vel=candidate["foot_vel"].flatten(1),
            upright=upright, risk=risk, heading=torso_forward_projection(quat)[:, None],
            prior_foot_pose=before["foot_pose"].flatten(1), prior_foot_vel=before["foot_vel"].flatten(1),
        )
        if getattr(self, "measure_route_errors", False) or (self.dense_signal is not None and "forward-speed-v1" in self.dense_signal.terms):
            state_fields["torso_quat"] = quat
        chunks = [torch.cat(tuple(state_fields.values()), dim=1).flatten()]
        group_info = []
        for surfaces, ids, view in self.contact_views:
            if not self.active[ids].any():
                continue
            force, point, normal, separation, counts, starts = view.get_contact_data(dt=DT)
            points = torch.cat((force, point, normal, separation), dim=1)
            chunks.extend((points.flatten(), counts.flatten().float(), starts.flatten().float()))
            group_info.append((surfaces, ids, points.shape, counts.shape))
        # Read hardware states and contact buffers in one GPU-to-CPU transfer
        # for the existing CPU reward tracker. No transfer per actor or joint.
        flat = torch.cat(chunks).cpu().numpy()
        offset = chunks[0].numel()
        packed_state = flat[:offset].reshape(self.count, -1)
        stops = np.cumsum([value.shape[1] for value in state_fields.values()])[:-1]
        states = dict(zip(state_fields, np.split(packed_state, stops, axis=1)))
        groups = []
        for surfaces, ids, point_shape, count_shape in group_info:
            point_count, pair_count = np.prod(point_shape), np.prod(count_shape)
            points = flat[offset:offset + point_count].reshape(point_shape)
            offset += point_count
            counts = flat[offset:offset + pair_count].reshape(count_shape).astype(np.int64)
            offset += pair_count
            starts = flat[offset:offset + pair_count].reshape(count_shape).astype(np.int64)
            offset += pair_count
            check_contact_buffer(counts, starts, point_shape[0])
            if self.elevated:
                # Raw PhysX point rows may be sparse. Use the pair starts and
                # counts to put each contact into its own foot-pose frame.
                for sensor, surface in zip(*np.nonzero(counts)):
                    start = starts[sensor, surface]
                    stop = start + counts[sensor, surface]
                    lane = ids[sensor // len(self.terrain_sensor_links)]
                    points[start:stop, 3] -= self.lane_z[lane]
            groups.append((surfaces, ids, points, counts, starts))
        return states, groups

    def _contacts(self, groups, motion, failed, point_contacts=None):
        sample = self.sequential and self.tick % POLICY_TICKS == 1
        if sample:
            from simulation.isaaclab.stair_sequential import SequentialContact
        result = [[] for _ in range(self.count)]
        nonfoot_by_link = [{} for _ in range(self.count)]
        impacts = [None] * self.count
        for surfaces, ids, points, counts, starts in groups:
            for sensor, surface in zip(*np.nonzero(counts)):
                lane_index, body = divmod(sensor, len(self.terrain_sensor_links))
                lane = ids[lane_index]
                if not self.active[lane]:
                    continue
                first = starts[sensor, surface]
                rows = points[first:first + counts[sensor, surface]]
                if point_contacts is not None and not failed[lane]:
                    point_contacts.append((lane, body, surfaces[surface], rows))
                if body >= len(FOOT_NAMES):
                    if failed[lane]:
                        continue
                    name = self.terrain_sensor_links[body]
                    if self.sequential and not (name in ("pelvis", "torso_link") or name.startswith("waist_")):
                        continue
                    impacts[lane] = peak_body_contact(impacts[lane], name, surfaces[surface], rows[:, 0],
                                                      rows[:, 1:4], rows[:, 4:7], rows[:, 7])
                    load = upward_normal_load(rows[:, 0], rows[:, 6])
                    if load > 0.:
                        nonfoot_by_link[lane][name] = nonfoot_by_link[lane].get(name, 0.) + load
                    continue
                rows = rows[rows[:, 0] > 0.]
                normal = rows[:, 4:7]
                if sample:
                    slip, horizontal = motion.tangent_speeds((lane, body), rows[:, 1:4], normal, include_horizontal=True)
                else:
                    slip = motion.tangent_speeds((lane, body), rows[:, 1:4], normal)
                for j, (row, speed) in enumerate(zip(rows, slip)):
                    if not np.isfinite(row).all() or not np.isfinite(speed):
                        if failed[lane]:
                            continue
                        raise RuntimeError(f"Nonfinite foot contact in active lane {lane}")
                    is_top = bool(row[6] >= MIN_TOP_NORMAL_Z)
                    if sample and is_top:
                        result[lane].append(SequentialContact(
                            surfaces[surface], body, float(row[0]), float(speed), True,
                            row[1:4].tolist(), row[4:7].tolist(), float(row[7]), float(horizontal[j])))
                        continue
                    details = (row[1:4].tolist(), row[4:7].tolist(), float(row[7])) if failed[lane] or not is_top or getattr(self.courses[lane], "stable_support", False) else ()
                    result[lane].append(Contact(surfaces[surface], body, float(row[0]), float(speed),
                                                is_top, *details))
        return result, nonfoot_by_link, impacts

    def advance(self, raw_action, *, after_substep=None, trace=None):
        """Execute one shared control interval and export only live-lane outcomes."""
        if not self.active.any():
            raise RuntimeError("Reset all lanes before starting a new rollout")
        action_tick = self.tick
        commands = self.observe()["command"].cpu().numpy()
        targets = self._targets(raw_action)
        if self.sequential:
            actions = raw_action.detach().cpu().numpy()
            for lane in np.flatnonzero(self.active):
                self.trackers[lane].record_action(actions[lane], self.lanes[lane])
        return self.advance_issued_targets(action_tick, commands, targets, after_substep=after_substep, trace=trace)

    def advance_issued_targets(self, action_tick, commands, targets, *, after_substep=None, trace=None):
        """Finish the existing 20 ms hold, including a restored mid-interval state."""
        remaining = action_tick + POLICY_TICKS - self.tick
        if not self.active.any() or action_tick % POLICY_TICKS or not 1 <= remaining <= POLICY_TICKS:
            raise ValueError("Issued target interval does not contain the current active physics tick")
        for slot, guard in self.response_guards:
            if self.active[slot]:
                guard.issued(action_tick, current_tick=self.tick)
        if trace is not None:
            trace.targets(targets)
        clips = ((targets["mapped_target"] - targets["applied_target"]).abs()
                 / (self.joints.speed / POLICY_HZ)).clamp(0., 1.).mean(dim=1).cpu().numpy()
        terms = [defaultdict(float) for _ in self.courses]
        terminals = [None] * self.count
        rejected = [None] * self.count
        for _ in range(remaining):
            before = self.state
            target = self.previous_target
            if self.sequential:
                target = torch.where(self.tick - action_tick < self.delay_ticks, self.old_target, target)
            requested = self.joints.kp * (target - before["q"]) - self.joints.kd * before["dq"]
            limited = requested.clamp(-self.joints.torque, self.joints.torque)
            if self.sequential:
                applied = torch.where(self.active_t[:, None], limited, 0.)
            else:
                driving = ((before["dq"] >= self.joints.speed) & (limited > 0.)) | (
                    (before["dq"] <= -self.joints.speed) & (limited < 0.))
                applied = torch.where(self.active_t[:, None] & ~driving, limited, 0.)
            self.view.set_dof_actuation_forces(applied.contiguous(), self.indices)
            if self.domain is not None:
                self.domain.push(self.tick + 1)
            self.sim.step(render=False)
            self.tick += 1
            if self.sim.current_time_step_index - self.engine_start != self.tick:
                raise RuntimeError("PhysX advanced outside the shared 2 ms candidate step")
            self.robot.update(DT)
            candidate = self._read_state()
            states, groups = self._substep_data(before, candidate)
            failed = self.active & (states["invalid"][:, 0] != 0)
            admitted = self.active & ~failed
            errors = ()
            if failed.any():
                bad_ids = self.indices[torch.as_tensor(failed, device=self.device)]
                errors = [None] * len(bad_ids) if self.sequential else self._reject_restore(before, bad_ids)
            pose = states["foot_pose"].reshape(self.count, 2, 7)
            foot_xyz = pose[..., :3].copy()
            motion = ContactMotion(self.slip_estimator, states["prior_foot_pose"].reshape(self.count, 2, 7), pose,
                                   states["prior_foot_vel"].reshape(self.count, 2, 6),
                                   states["foot_vel"].reshape(self.count, 2, 6), DT)
            point_contacts = [] if trace is not None else None
            contacts, nonfoot_by_link, impacts = self._contacts(
                groups, motion, failed, point_contacts,
            )
            for index, error in zip(np.flatnonzero(failed), errors):
                diagnostic = dict(position_bounds=self.position_trip_bounds, tripped=self.tripped[:, index]) if self.sequential else {}
                violations = self.joints.violations(candidate["q"][index], candidate["dq"][index],
                                                   candidate["torque"][index], **diagnostic)
                rejected[index] = dict(
                    candidate_tick=int(self.accepted_ticks[index] + 1), accepted_tick=int(self.accepted_ticks[index]),
                    candidate={key: value[index].clone() for key, value in candidate.items()},
                    violations=violations or [dict(field="nonfinite_body_state")],
                    requested_torque=requested[index].clone(), applied_torque=applied[index].clone(),
                    restoration_max_abs_error=error, foot_contacts=[asdict(item) for item in contacts[index]],
                )
                if trace is not None:
                    trace.reject(int(index), rejected[index])
                terminals[index] = "hardware_limit_exceeded"
                rejected_reward = self.trackers[index].terminate(terminals[index])
                apply_training_response_cost(self.trackers[index], rejected_reward, terminals[index])
                for name, value in rejected_reward.items():
                    terms[index][name] += value

            xyz = states["torso_xyz"].copy()
            xyz[:, 1] -= self.lanes
            foot_xyz[:, :, 1] -= self.lanes[:, None]
            admitted_t = torch.as_tensor(admitted, device=self.device)
            for key, observed in candidate.items():
                mask = admitted_t.reshape((self.count,) + (1,) * (observed.ndim - 1))
                self.state[key] = torch.where(mask, observed, before[key])
            self.accepted_ticks += admitted
            if getattr(self, "measure_route_errors", False):
                w, x, y, z = states["torso_quat"][admitted].T
                yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                self.route_error_sums[admitted, 0] += abs(xyz[admitted, 1])
                self.route_error_sums[admitted, 1] += np.degrees(abs(yaw))
            for index in np.flatnonzero(admitted):
                loads = nonfoot_by_link[index]
                reward, reason = self.trackers[index].step(
                    xyz[index], states["torso_vel"][index], float(states["upright"][index, 0]), contacts[index],
                    states["risk"][index], clips[index], commands[index], foot_xyz=foot_xyz[index],
                    heading_forward_x=float(states["heading"][index, 0]),
                    nonfoot_upward_load_n=sum(loads.values()), nonfoot_support_by_link=loads,
                    nonfoot_impact=impacts[index], yaw_rate=float(states["yaw_rate"][index, 0]),
                )
                gate = getattr(self.command_source, "gate", None)
                aborts = getattr(gate, "aborted", None)
                if reason is None and aborts is not None and aborts[index]:
                    reason = "entry_reacquisition_failed"
                    for name, value in self.trackers[index].terminate(reason).items():
                        reward[name] += value
                apply_training_response_cost(self.trackers[index], reward, reason)
                for name, value in reward.items():
                    terms[index][name] += value
                if reason is not None:
                    terminals[index] = reason
            if self.dense_signal is not None and admitted.any():
                loads = np.asarray([tracker.value_load for tracker in self.trackers])
                thresholds = np.asarray([tracker.threshold for tracker in self.trackers])
                vx = states["torso_vel"][:,0]
                if "torso_quat" in states:
                    from simulation.isaaclab.stair_dense_signals import body_heading_velocity
                    vx = body_heading_velocity(states["torso_quat"], states["torso_vel"])
                costs = self.dense_signal.cost_terms(states["prior_foot_pose"].reshape(self.count,2,7), pose,
                                                loads, thresholds, vx, commands)
                if self.dense_signal.placement is not None:
                    from simulation.isaaclab.stair_first_landing import PROFILE
                    for slot in np.flatnonzero(admitted):
                        terms[slot][PROFILE] += self.dense_signal.placement.reward(
                            slot, self.trackers[slot], pose[slot], contacts[slot])
                for name, values in costs.items():
                    for slot in np.flatnonzero(admitted):
                        terms[slot][name] += float(values[slot])
            observer = getattr(self, "observe_first_edge", None)
            if observer is not None:
                observer(self, admitted, pose, contacts)
            if trace is not None:
                trace.substep(self, admitted, action_tick, requested, applied, contacts,
                              nonfoot_by_link, states["heading"][:, 0], point_contacts)
            done_ids = [index for index, reason in enumerate(terminals) if self.active[index] and reason is not None]
            if done_ids:
                self.active[done_ids] = False
                self.active_t = torch.as_tensor(self.active.copy(), device=self.device)
                for index in done_ids:
                    self.terminations[index] = terminals[index]
                self._park(self.indices[done_ids])
            if after_substep is not None:
                after_substep(self)
            if not self.active.any():
                break
        return dict(**targets, reward_terms=[dict(entry) for entry in terms],
                    terminal=terminals, rejected_candidates=rejected)
