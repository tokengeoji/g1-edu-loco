# Author: Codex (IIC)
"""Run Unitree's published G1 29-DoF velocity policy with its deployment configuration."""
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from g1stairs.monitoring.telemetry import JOINT_NAMES


UNITREE_RL_LAB_REVISION = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
POLICY_PATH = Path("/opt/unitree_g1_velocity/policy.onnx")
DEPLOY_PATH = POLICY_PATH.with_name("deploy.yaml")
POLICY_SHA256 = "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"
DEPLOY_SHA256 = "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"
OBSERVATIONS = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos_rel",
                "joint_vel_rel", "last_action")


class VelocityPolicy:
    """Accept and return native PhysX joint order. ONNX and its history use policy order."""

    def __init__(self, dof_names, directory=POLICY_PATH.parent):
        directory = Path(directory)
        model = (directory / POLICY_PATH.name).read_bytes()
        deployment = (directory / DEPLOY_PATH.name).read_bytes()
        for name, data, expected in ((POLICY_PATH.name, model, POLICY_SHA256),
                                     (DEPLOY_PATH.name, deployment, DEPLOY_SHA256)):
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"{name} differs from Unitree's pinned 29-DoF release")
        cfg = yaml.safe_load(deployment)
        hardware_names = [name + "_joint" for name in JOINT_NAMES]
        native_names = list(dof_names)
        if len(native_names) != len(hardware_names) or set(native_names) != set(hardware_names):
            raise ValueError(f"Expected the G1 29-DoF articulation, got {native_names}")

        # Unitree's C++ joint_ids_map[i] is the HG motor index of policy output i.
        hardware_order = [hardware_names.index(name) for name in native_names]
        self._native_to_policy = [native_names.index(hardware_names[i]) for i in cfg["joint_ids_map"]]
        self._policy_to_native = np.argsort(self._native_to_policy)
        self._default_policy = np.asarray(cfg["default_joint_pos"], dtype=np.float32)
        self.default_pos = self._default_policy[self._policy_to_native]
        # Unitree publishes motor gains in HG motor order and target offsets in policy order.
        self.kp = np.asarray(cfg["stiffness"], dtype=np.float32)[hardware_order]
        self.kd = np.asarray(cfg["damping"], dtype=np.float32)[hardware_order]
        self.step_dt = cfg["step_dt"]
        ranges = cfg["commands"]["base_velocity"]["ranges"]
        self._limits = np.array([ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")], dtype=np.float32)
        action = cfg["actions"]["JointPositionAction"]
        self._action_scale = np.asarray(action["scale"], dtype=np.float32)
        self._action_offset = np.asarray(action["offset"], dtype=np.float32)
        # The pinned config uses five samples per term, with the oldest sample first.
        self._scales = [np.asarray(cfg["observations"][name]["scale"], dtype=np.float32)
                        for name in OBSERVATIONS]
        self._history = [np.zeros((cfg["observations"][name]["history_length"], scale.size), dtype=np.float32)
                         for name, scale in zip(OBSERVATIONS, self._scales)]
        self.last_observation = np.zeros(sum(history.size for history in self._history), dtype=np.float32)
        self._last_action = np.zeros(len(native_names), dtype=np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self._prime_history = True
        self._last_action.fill(0)
        self.last_observation.fill(0)

    def clip_command(self, commands):
        return np.clip(np.asarray(commands, dtype=np.float32), self._limits[:, 0], self._limits[:, 1])

    def targets(self, angular_velocity, gravity, commands, q, dq):
        positions = np.asarray(q, dtype=np.float32)[self._native_to_policy]
        velocities = np.asarray(dq, dtype=np.float32)[self._native_to_policy]
        terms = (angular_velocity, gravity, self.clip_command(commands), positions - self._default_policy,
                 velocities, self._last_action)
        offset = 0
        for term, scale, history in zip(terms, self._scales, self._history):
            sample = np.asarray(term, dtype=np.float32) * scale
            if self._prime_history:
                history[:] = sample
            else:
                history[:-1] = history[1:]
                history[-1] = sample
            self.last_observation[offset:offset + history.size] = history.ravel()
            offset += history.size
        self._prime_history = False
        raw = self._session.run(["actions"], {"obs": self.last_observation[None, :]})[0][0]
        self._last_action[:] = raw
        return (raw * self._action_scale + self._action_offset)[self._policy_to_native]
