# Author: Codex (IIC)
"""Released Stair observations and conservative joint-side control for Isaac Lab."""
from collections import deque
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch
import yaml

from simulation.isaaclab.stair_dynamics import configured_dynamics
from simulation.mujoco.depth_profile import CAMERA_RANGE_M, quantize_depth_m
from simulation.policy.prepare import FILES, verify
from simulation.policy.training_prep.ppo_rollout import raw_action_distribution
from simulation.policy.training_prep.stair_network import StairMeanPolicy

PHYSICS_HZ = 500
POLICY_HZ = 50
DEPTH_HZ = 30
POLICY_TICKS = PHYSICS_HZ // POLICY_HZ
OBS_TERMS = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions")
OBS_WIDTHS = (3, 3, 3, 29, 29, 29)
DEPTH_HIST_SLOTS = tuple(range(-36, 0, 5))
CONTRACT = (Path(__file__).resolve().parents[2] / "docs" / "experiments"
            / "2026-12-09-hiking-reproduction" / "hardware-capability.csv")


class ConfigLoader(yaml.SafeLoader):
    """Read the release's tagged tuples and slice sequences without executing objects."""


for tag in ("python/tuple", "python/object/apply:builtins.slice"):
    ConfigLoader.add_constructor("tag:yaml.org,2002:" + tag, ConfigLoader.construct_sequence)


def load_config(model_dir):
    path = Path(model_dir)
    contents = {name: verify((path / name).read_bytes(), checksum) for name, checksum in FILES.items()}
    return yaml.load(contents["params/env.yaml"], Loader=ConfigLoader)


def resolve_joint(config, name, default=None):
    if isinstance(config, (int, float)):
        return config
    for pattern, value in config.items():
        if re.fullmatch(pattern, name):
            return value
    if default is None:
        raise ValueError(f"Missing release configuration for {name}")
    return default


class StairInputs:
    """Single environment sensor history and actor inference, with raw-action accounting."""

    def __init__(self, model_dir, device, *, net=None):
        self.cfg = load_config(model_dir)
        self.device = torch.device(device)
        self.net = (StairMeanPolicy(model_dir) if net is None else net).eval().to(self.device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        terms = self.cfg["observations"]["policy"]
        self.scales = tuple(terms[name]["scale"] or 1.0 for name in OBS_TERMS)
        if self.scales != (0.25, 1.0, 1.0, 1.0, 0.05, 1.0):
            raise ValueError("Unexpected observation scales in the verified release")
        if any(terms[name]["history_length"] != 8 for name in OBS_TERMS):
            raise ValueError("Expected eight body states per observation term")
        camera = self.cfg["scene"]["camera"]
        pattern, pipeline = camera["pattern_cfg"], camera["noise_pipeline"]
        if ((pattern["height"], pattern["width"]) != (36, 64)
                or tuple(pipeline["crop_and_resize"]["crop_region"]) != (18, 0, 16, 16)
                or pipeline["crop_and_resize"]["resize_shape"] is not None
                or camera["data_histories"]["distance_to_image_plane_noised"] != 37
                or camera["update_period"] != 1 / POLICY_HZ):
            raise ValueError("Unexpected release camera or depth-history layout")
        blur = pipeline["gaussian_blur"]
        self.far = pipeline["depth_normalization"]["depth_range"][1]
        if (blur["kernel_size"], blur["sigma"], self.far) != (3, 1, 2.5):
            raise ValueError("Unexpected release depth filter")
        kernel = np.exp(-0.5 * np.arange(-1, 2, dtype=np.float64) ** 2)
        self.kernel = kernel / kernel.sum()
        self.reset()

    def reset(self):
        self.histories = [deque(maxlen=8) for _ in OBS_TERMS]
        self.depth_history = deque(maxlen=37)
        self.previous = torch.zeros(29, device=self.device)
        self.latest = None
        self.frame_id = -1
        self.last_observation_tick = None
        self.last_inference_tick = None

    def exposure_due(self, tick):
        """Nominal 30 Hz is quantized to the first accepted 2 ms physics tick."""
        return tick * DEPTH_HZ >= (self.frame_id + 1) * PHYSICS_HZ

    def capture(self, axial_depth, tick):
        """Store one real exposure from a simulated sensor, using metres and NaN for misses."""
        if tick != ((self.frame_id + 1) * PHYSICS_HZ + DEPTH_HZ - 1) // DEPTH_HZ:
            raise ValueError(f"Depth exposure missed or repeated at physics tick {tick}")
        depth = axial_depth.detach().cpu().numpy() if isinstance(axial_depth, torch.Tensor) else np.asarray(axial_depth)
        if depth.shape != (36, 64):
            raise ValueError(f"Expected one 36×64 axial depth image, got {depth.shape}")
        visible = np.isfinite(depth) & (depth >= CAMERA_RANGE_M[0]) & (depth <= CAMERA_RANGE_M[1])
        raw = quantize_depth_m(np.where(visible, depth, np.nan))
        normalized = self.preprocess(raw)
        self.frame_id += 1
        image = torch.as_tensor(normalized, device=self.device)
        self.latest = (self.frame_id, tick, image)
        return raw, normalized

    def preprocess(self, raw):
        """Match the MuJoCo controller's crop, saturation, reflect blur and scale."""
        image = np.minimum(np.nan_to_num(raw[18:, 16:-16], nan=self.far), self.far)
        for axis in (0, 1):
            pads = [(0, 0), (0, 0)]
            pads[axis] = (1, 1)
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(image, pads, mode="reflect"), 3, axis=axis)
            image = windows @ self.kernel
        return np.clip(image / self.far, 0.0, 1.0).astype(np.float32)

    @torch.inference_mode()
    def observe(self, tick, torso_angular_b, torso_gravity_b, command, q_rel_actor, dq_actor):
        """Consume one policy tick, including a successor used only for bootstrapping."""
        expected = 0 if self.last_observation_tick is None else self.last_observation_tick + POLICY_TICKS
        if tick != expected or self.latest is None or self.exposure_due(tick):
            raise ValueError(f"Observation at tick {tick} requires current depth and policy tick {expected}")
        if not self.depth_history:
            self.depth_history.extend([self.latest] * self.depth_history.maxlen)
        else:
            self.depth_history.append(self.latest)
        selected = [self.depth_history[i] for i in DEPTH_HIST_SLOTS]
        depth = torch.stack([image for _, _, image in selected])[None]
        previous = self.previous
        inputs = (torso_angular_b, torso_gravity_b, command, q_rel_actor, dq_actor, previous)
        body = [torch.as_tensor(value, dtype=torch.float32, device=self.device) for value in inputs]
        if tuple(term.shape for term in body) != tuple((n,) for n in OBS_WIDTHS):
            raise ValueError("Expected single environment: body term widths 3,3,3,29,29,29")
        normalized = [value * scale for value, scale in zip(body, self.scales)]
        for term, history in zip(normalized, self.histories):
            if not history:
                history.extend([term] * history.maxlen)
            else:
                history.append(term)
        body_history = torch.cat([torch.stack(tuple(history)).flatten() for history in self.histories])[None]
        if not torch.isfinite(body_history).all():
            raise ValueError("Nonfinite body observation")
        self.last_observation_tick = tick
        return dict(
            observation_tick=tick, body_history=body_history, depth_history=depth,
            body_observation=torch.cat(body), body_observation_normalized=torch.cat(normalized),
            previous_raw_action=previous, depth_frame_ids=tuple(frame_id for frame_id, _, _ in selected),
            depth_frame_ticks=tuple(frame_tick for _, frame_tick, _ in selected),
        )

    @torch.inference_mode()
    def sample(self, observation, log_std=None):
        """Sample the current observation once, before joint mapping and clipping."""
        tick = observation["observation_tick"]
        expected = 0 if self.last_inference_tick is None else self.last_inference_tick + POLICY_TICKS
        if tick != expected or tick != self.last_observation_tick:
            raise ValueError(f"Inference at tick {tick} requires the current unsampled observation at {expected}")
        body_history, depth = observation["body_history"], observation["depth_history"]
        embedding = self.net.encoder(depth)
        actor_input = torch.cat((body_history, embedding), dim=1)
        mean = self.net.actor(actor_input)[0]
        if log_std is None:
            raw, log_prob, raw_std = mean, None, None
        else:
            distribution = raw_action_distribution(mean, log_std)
            raw = distribution.sample()
            log_prob = distribution.log_prob(raw)
            raw_std = distribution.base_dist.scale
            if not torch.isfinite(log_prob):
                raise ValueError("Nonfinite raw action log probability")
        if not torch.isfinite(raw).all():
            raise ValueError("Nonfinite raw action")
        self.previous = raw
        self.last_inference_tick = tick
        return dict(
            mean_raw_action=mean, raw_action=raw, raw_action_log_prob=log_prob, raw_action_std=raw_std,
            embedding=embedding, actor_input=actor_input, **observation,
        )

    def infer(self, tick, torso_angular_b, torso_gravity_b, command, q_rel_actor, dq_actor, log_std=None):
        observation = self.observe(tick, torso_angular_b, torso_gravity_b, command, q_rel_actor, dq_actor)
        return self.sample(observation, log_std)


def _contract_rows():
    with CONTRACT.open() as stream:
        rows = {row["item"]: row for row in csv.DictReader(stream) if row["category"] == "joint"}
    if len(rows) != 29 or {int(row["actor_index"]) for row in rows.values()} != set(range(29)):
        raise ValueError("Invalid 29-axis LAB hardware contract")
    return rows


class JointControl:
    """Keep observation mapping, target limiting and explicit 500 Hz PD in one contract."""

    def __init__(self, cfg, robot, device):
        self.names = tuple(robot.joint_names)
        physx = robot.data
        self.device = torch.device(device)
        rows = _contract_rows()
        if len(self.names) != 29 or set(self.names) != rows.keys():
            raise ValueError("PhysX must contain all and only the 29 LAB joints")
        ordered = [rows[name] for name in self.names]
        self.mapping = torch.tensor([int(row["actor_index"]) for row in ordered], device=self.device)
        self.inverse_mapping = self.mapping.argsort()
        self.sign = self._column(ordered, "actor_to_mj_sign")
        if not torch.equal(self.sign, self._tensor([-1 if name.startswith("waist_") else 1 for name in self.names])):
            raise ValueError("Unexpected LAB axis signs")
        self.lab_axes = np.array([json.loads(row["axis_local_xyz"]) for row in ordered])
        setup = cfg["scene"]["robot"]
        groups = []
        for name in self.names:
            matches = [group for group in setup["actuators"].values()
                       if any(re.fullmatch(pattern, name) for pattern in group["joint_names_expr"])]
            if len(matches) != 1:
                raise ValueError(f"Expected one release actuator group for {name}")
            groups.append(matches[0])

        def gains(key):
            return self._tensor([resolve_joint(group[key], name) for name, group in zip(self.names, groups)])

        actor_default = self._tensor([resolve_joint(setup["init_state"]["joint_pos"], name, 0.0)
                                      for name in self.names])
        self.q_default = actor_default * self.sign
        self.scale = self._tensor([resolve_joint(cfg["actions"]["joint_pos"]["scale"], name) for name in self.names])
        self.kp, self.kd = gains("stiffness"), gains("damping")
        self.release_armature = gains("armature")
        self.dynamics = configured_dynamics()
        self.asset_armature = physx.joint_armature[0].clone()
        self.set_armature(robot, self.dynamics["armature"], write=self.dynamics["armature"] == "release")
        self.usd_pos = physx.joint_pos_limits[0].clone()
        self.usd_speed = physx.joint_vel_limits[0].clone()
        self.usd_torque = physx.joint_effort_limits[0].clone()
        # Float32 PhysX joints must remain inside the source bounds after rounding.
        # USD limits already use engine precision, while the LAB source uses radians at float64.
        declared = np.array([[float(row["lower_rad"]), float(row["upper_rad"])] for row in ordered])
        rounded = declared.astype(np.float32)
        rounded[:, 0] = np.where(rounded[:, 0] < declared[:, 0],
                                 np.nextafter(rounded[:, 0], np.float32(np.inf)), rounded[:, 0])
        rounded[:, 1] = np.where(rounded[:, 1] > declared[:, 1],
                                 np.nextafter(rounded[:, 1], np.float32(-np.inf)), rounded[:, 1])
        lab = self._tensor(rounded)
        self.lower = torch.maximum(lab[:, 0], self.usd_pos[:, 0])
        self.upper = torch.minimum(lab[:, 1], self.usd_pos[:, 1])
        self.speed = torch.minimum(torch.minimum(self._column(ordered, "max_speed_rad_s"),
                                                  gains("velocity_limit_sim")), self.usd_speed)
        self.torque = torch.minimum(torch.minimum(self._column(ordered, "max_torque_nm"),
                                                   gains("effort_limit_sim")), self.usd_torque)
        columns = ((self.q_default, "q_default_mj_rad"), (self.scale, "action_scale_rad"),
                   (self.kp, "kp_nm_rad"), (self.kd, "kd_nm_s_rad"))
        for actual, key in columns:
            torch.testing.assert_close(actual, self._column(ordered, key), rtol=0.0, atol=1e-7)
        if (not torch.isfinite(torch.stack((self.lower, self.upper, self.speed, self.torque))).all()
                or (self.lower >= self.upper).any() or (self.speed <= 0).any() or (self.torque <= 0).any()
                or (self.q_default < self.lower).any() or (self.q_default > self.upper).any()):
            raise ValueError("Release defaults or common LAB/USD limits are invalid")
        self.previous_target = None

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def set_armature(self, robot, mode, *, write):
        values = {"asset": self.asset_armature, "release": self.release_armature}[mode]
        if write:
            robot.write_joint_armature_to_sim(values)
        readback = robot.root_physx_view.get_dof_armatures().to(self.device)
        if not torch.equal(readback, values.expand_as(readback)):
            raise RuntimeError("Active PhysX joint armatures differ from the configured 29-axis values")
        self.engine_armature = readback[0].clone()
        self.dynamics["armature"] = mode

    def _column(self, rows, key):
        return self._tensor([float(row[key]) for row in rows])

    def reset(self, q_engine):
        if self.violations(q_engine, torch.zeros_like(q_engine), torch.zeros_like(q_engine)):
            raise ValueError("Reset joint pose exceeds the LAB/USD bounds")
        self.previous_target = q_engine.clone()

    def observe(self, q_engine, dq_engine):
        return ((q_engine - self.q_default) * self.sign)[self.inverse_mapping], (dq_engine * self.sign)[self.inverse_mapping]

    def targets(self, raw_action):
        if raw_action.shape != (29,) or not torch.isfinite(raw_action).all():
            raise ValueError("Expected 29 finite raw actions")
        if self.previous_target is None:
            raise RuntimeError("Reset the controller to the actual initial joint positions")
        mapped = self.q_default + self.scale * raw_action[self.mapping] * self.sign
        position_limited = mapped.clamp(self.lower, self.upper)
        actual = self.limit_target(position_limited, self.previous_target)
        self.previous_target = actual
        return mapped, position_limited, actual

    def limit_target(self, position_limited, previous):
        """Limit the virtual equilibrium point; physical speed and torque are guarded separately."""
        if self.dynamics["target_limit"] == "position-only":
            return position_limited
        delta = self.speed.double() / POLICY_HZ
        lower = previous.double() - delta
        upper = previous.double() + delta
        actual = position_limited.double().clamp(lower, upper).float()
        actual = torch.where((actual.double() < lower) | (actual.double() > upper),
                             actual.nextafter(previous), actual)
        return actual.clamp(self.lower, self.upper)

    def effort(self, q_engine, dq_engine):
        requested = self.kp * (self.previous_target - q_engine) - self.kd * dq_engine
        limited = requested.clamp(-self.torque, self.torque)
        driving = ((dq_engine >= self.speed) & (limited > 0)) | ((dq_engine <= -self.speed) & (limited < 0))
        return requested, torch.where(driving, 0.0, limited)

    def joint_risk(self, q_engine, dq_engine):
        """Reward-only joint risk inside the outer 5% angle and 20% speed margins."""
        position_margin = torch.minimum(q_engine - self.lower, self.upper - q_engine)
        speed_margin = self.speed - dq_engine.abs()
        angle_risk = 1.0 - position_margin / (0.05 * (self.upper - self.lower))
        speed_risk = 1.0 - speed_margin / (0.20 * self.speed)
        return torch.maximum(angle_risk, speed_risk).clamp(0.0, 1.0)

    def violations(self, q_engine, dq_engine, torque_engine, *, position_bounds=None, tripped=None):
        lower, upper = (self.lower, self.upper) if position_bounds is None else position_bounds
        positions = torch.maximum(lower - q_engine, q_engine - upper)
        limits = torch.stack((positions, dq_engine.abs() - self.speed, torque_engine.abs() - self.torque))
        failed = ((~limits.isfinite()) | (limits > 0)) if tripped is None else tripped
        if not failed.any():
            return []
        values = (q_engine, dq_engine, torque_engine)
        bounds = ((lower, upper), (-self.speed, self.speed), (-self.torque, self.torque))
        kinds = ("position_rad", "velocity_rad_s", "actuator_torque_nm")
        report = []
        for kind, idx in failed.nonzero().tolist():
            val, excess = values[kind][idx], limits[kind, idx]
            report.append(dict(kind=kinds[kind], joint=self.names[idx],
                               value=float(val) if val.isfinite() else None,
                               bounds=[float(bound[idx]) for bound in bounds[kind]],
                               excess=float(excess) if excess.isfinite() else None))
        return report

    def contract(self):
        return dict(
            order_physx=list(self.names), actor_indices=self.mapping.tolist(), actor_to_physx_sign=self.sign.tolist(),
            lab_local_axes=self.lab_axes.tolist(), q_default_rad=self.q_default.tolist(),
            action_scale_rad=self.scale.tolist(), position_lower_rad=self.lower.tolist(),
            position_upper_rad=self.upper.tolist(), max_speed_rad_s=self.speed.tolist(),
            max_target_delta_rad_per_20ms=((self.speed / POLICY_HZ).tolist()
                                          if self.dynamics["target_limit"] == "position-and-slew" else None),
            max_motor_torque_nm=self.torque.tolist(),
            kp_nm_per_rad=self.kp.tolist(), kd_nm_per_rad_s=self.kd.tolist(),
            initial_usd_position_bounds_rad=self.usd_pos.tolist(), initial_usd_speed_cap_rad_s=self.usd_speed.tolist(),
            initial_usd_torque_cap_nm=self.usd_torque.tolist(), release_armature=self.release_armature.tolist(),
            physx_asset_armature=self.asset_armature.tolist(), physx_active_armature=self.engine_armature.tolist(),
            dynamics=self.dynamics.copy(),
        )

    def verify_axes(self, robot, sim, stage, robot_path):
        """Read live local link rotations after zero and joint-wise virtual perturbations.

        This runs before the episode, with no physics steps or policy actions. Actor
        waist signs come from the LAB torso-root mapping after the native PhysX axes
        match the pelvis-root MuJoCo axes.
        """
        from pxr import Usd, UsdPhysics
        from scipy.spatial.transform import Rotation

        asset = stage.GetPrimAtPath(robot_path)
        joints = {p.GetName(): UsdPhysics.RevoluteJoint(p)
                  for p in Usd.PrimRange(asset, Usd.TraverseInstanceProxies()) if p.IsA(UsdPhysics.RevoluteJoint)}
        if set(joints) != set(self.names):
            raise ValueError("Unable to locate the 29 USD revolute joints for the live articulation")
        body_ids = {name: i for i, name in enumerate(robot.body_names)}
        pairs = []
        usd_zero = []
        for name in self.names:
            parent, = joints[name].GetBody0Rel().GetTargets()
            child, = joints[name].GetBody1Rel().GetTargets()
            pairs.append((body_ids[parent.name], body_ids[child.name]))
            bases = [getter().Get() for getter in (joints[name].GetLocalRot0Attr, joints[name].GetLocalRot1Attr)]
            rotations = [Rotation.from_quat((*quat.GetImaginary(), quat.GetReal())) for quat in bases]
            usd_zero.append(rotations[0] * rotations[1].inv())

        pairs = np.array(pairs)
        view = robot.root_physx_view
        before = view.get_dof_positions().clone()
        perturbation = torch.linspace(0.01, 0.03, 29, dtype=before.dtype, device=before.device)
        indices = torch.arange(before.shape[0], dtype=torch.int32, device=before.device)

        def local_rotations(positions):
            view.set_dof_positions(positions, indices)
            sim.physics_sim_view.update_articulations_kinematic()
            q_xyzw = view.get_link_transforms()[0, :, 3:].detach().cpu().numpy()
            parent = Rotation.from_quat(q_xyzw[pairs[:, 0]])
            child = Rotation.from_quat(q_xyzw[pairs[:, 1]])
            return parent.inv() * child

        try:
            zero = local_rotations(torch.zeros_like(before))
            moved = local_rotations(perturbation[None].expand_as(before).contiguous())
        finally:
            robot.write_joint_position_to_sim(before)
            sim.physics_sim_view.update_articulations_kinematic()
        observed = (zero.inv() * moved).as_rotvec()
        expected = self.lab_axes * perturbation.cpu().numpy()[:, None]
        zero_error = np.array([(model.inv() * actual).magnitude() for model, actual in zip(usd_zero, zero)])
        if (not np.isfinite(zero_error).all() or np.max(zero_error) > 2e-4
                or not np.allclose(observed, expected, rtol=1e-3, atol=2e-5)):
            errors = np.linalg.norm(observed - expected, axis=1)
            failed = {name: [float(e), float(z)] for name, e, z in zip(self.names, errors, zero_error)
                      if not np.isfinite([e, z]).all() or e > 2e-5 or z > 2e-4}
            raise ValueError(f"Live PhysX signs/axes or USD zero mismatch: {failed}")
        return dict(joint_pair_indices=pairs.tolist(), positive_perturbation_rad=perturbation.tolist(),
                    measured_local_rotation_rad=observed.tolist(), usd_zero_error_rad=zero_error.tolist())
