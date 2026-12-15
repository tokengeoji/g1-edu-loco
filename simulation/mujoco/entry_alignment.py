# Author: Codex (IIC)
"""Simulator-truth alignment on the flat approach to a G1 Stair policy handoff."""
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import math

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from simulation.policy.rollout import JOINTS
from src.g1stairs.monitoring.telemetry import JOINT_NAMES


@dataclass
class EntryAlignment:
    mode: str
    edge_x: float
    switch_distance: float = .42
    distance_band: float = .065
    lateral_band: float = .04
    yaw_band: float = math.radians(3)
    stop_speed: float = .08
    stop_yaw_rate: float = .15
    load_threshold_n: float = 25.
    stop_duration: float = .10
    command_scale: float = 1.
    settled_s: float = field(default=0., init=False)
    zero_command_s: float = field(default=0., init=False)
    braking: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.mode not in ('none', 'yaw', 'position', 'both'):
            raise ValueError(f'Unknown alignment mode {self.mode}')
        if not 0. < self.command_scale <= 1.:
            raise ValueError('Expected a velocity command scale in (0, 1]')

    def step(self, x, y, yaw, vx, vy, wz, left_load, right_load, dt):
        """Pose and velocity are in course/world axes, loads are normal forces in N."""
        if dt <= 0 or not np.isfinite((x, y, yaw, vx, vy, wz, left_load, right_load, dt)).all():
            raise ValueError('Expected finite approach measurements and a positive time step')
        correct_y = self.mode in ('position', 'both')
        correct_yaw = self.mode in ('yaw', 'both')
        dx = self.edge_x - self.switch_distance - x
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        # Begin braking inside an inner band. Leave braking if the actual stopped
        # pose escapes the outer band, e.g. the body coasts past the target.
        fraction = 1. if self.braking else .7
        self.braking = (abs(dx) <= fraction * self.distance_band
                        and (not correct_y or abs(y) <= fraction * self.lateral_band)
                        and (not correct_yaw or abs(yaw) <= fraction * self.yaw_band))
        if self.braking:
            # Time and loads refer to the *previously applied* zero command.
            stable = (self.zero_command_s > 0. and math.hypot(vx, vy) <= self.stop_speed
                      and abs(wz) <= self.stop_yaw_rate
                      and min(left_load, right_load) >= self.load_threshold_n)
            self.settled_s = self.settled_s + dt if stable else 0.
            self.zero_command_s += dt
            return np.zeros(3), self.settled_s + 1e-12 >= self.stop_duration
        self.settled_s = self.zero_command_s = 0.
        forward = np.clip(1.7 * dx, -.22, .4)
        c, s = math.cos(yaw), math.sin(yaw)
        if correct_y:
            lateral = np.clip(-2.5 * y, -.25, .25)
            body_x, body_y = c * forward + s * lateral, -s * forward + c * lateral
        else:
            body_x, body_y = forward, 0.
        yaw_rate = np.clip(-2. * yaw, -.2, .2) if correct_yaw else 0.
        command = np.array([np.clip(body_x, -.5, 1.), np.clip(body_y, -.3, .3), yaw_rate])
        return self.command_scale * command, False


class UnitreeFlat:
    """Frozen Unitree velocity/v0 ONNX, with native axes mapped to VirtualG1 order."""
    policy_sha256 = '610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f'
    config_sha256 = '64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63'

    def __init__(self, robot, unitree_repo=Path('/workspace/unitree_rl_lab')):
        release = Path(unitree_repo) / 'deploy/robots/g1_29dof/config/policy/velocity/v0'
        graph = (release / 'exported/policy.onnx').read_bytes()
        config = (release / 'params/deploy.yaml').read_bytes()
        if (sha256(graph).hexdigest(), sha256(config).hexdigest()) != (self.policy_sha256, self.config_sha256):
            raise ValueError('Unrecognized Unitree velocity/v0 release')
        cfg = yaml.safe_load(config)
        options = ort.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(graph, options, providers=['CPUExecutionProvider'])
        sdk_to_robot = np.array([JOINTS.index(n + '_joint') for n in JOINT_NAMES])
        self.order = sdk_to_robot[cfg['joint_ids_map']]
        self.inverse = np.argsort(self.order)
        self.neutral = np.asarray(cfg['default_joint_pos'], dtype=np.float32)
        self.default = self.neutral[self.inverse]
        action = cfg['actions']['JointPositionAction']
        self.scale, self.offset = np.asarray(action['scale']), np.asarray(action['offset'])
        self.kp = np.asarray(cfg['stiffness'])[np.argsort(sdk_to_robot)]
        self.kd = np.asarray(cfg['damping'])[np.argsort(sdk_to_robot)]
        self.pelvis = robot.model.body('pelvis').id
        terms = ('base_ang_vel', 'projected_gravity', 'velocity_commands', 'joint_pos_rel', 'joint_vel_rel', 'last_action')
        obs = cfg['observations']
        self.scales = [np.asarray(obs[t]['scale'], dtype=np.float32) for t in terms]
        self.history = [deque(maxlen=obs[t]['history_length']) for t in terms]
        self.raw = np.zeros(29, dtype=np.float32)
        self.n_calls = 0

    def target(self, robot, cmd):
        data = robot.data
        local = np.empty(6)
        mujoco.mj_objectVelocity(robot.model, data, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis, local, 1)
        terms = (local[:3], -data.xmat[self.pelvis].reshape(3, 3)[2], cmd,
                 data.qpos[robot.qidx[self.order]] - self.neutral, data.qvel[robot.vidx[self.order]], self.raw)
        for history, term, scale in zip(self.history, terms, self.scales):
            value = np.asarray(term, dtype=np.float32) * scale
            if history:
                history.append(value)
            else:
                history.extend([value] * history.maxlen)
        obs = np.concatenate([np.concatenate(q) for q in self.history])
        self.raw = self.session.run(['actions'], {'obs': obs[None]})[0][0]
        self.n_calls += 1
        if not np.isfinite(self.raw).all():
            raise ValueError('Nonfinite Unitree velocity/v0 output')
        return (self.offset + self.scale * self.raw)[self.inverse]
