# Author: Codex (IIC)
"""Run Unitree's G1 EDU 29-DOF velocity policy in NVIDIA Isaac Gym Preview 4."""
import math
from pathlib import Path

# Native bindings must load before importing torch.
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_rotate, quat_rotate_inverse
import torch
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.g1.g1_env import G1Robot
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict, parse_sim_params, set_seed
from legged_gym.utils.isaacgym_utils import get_euler_xyz
from g1_teleop.control import GAIT_IDS, LAB_RUN_FSM, PULSE_SECONDS, VELOCITY
from simulation.session.fsm import STANDBY, SessionController
from simulation.session.recording import clean_json, digest, revision
from simulation.session.shell import ISAAC_501_LABEL, ISAAC_WALK_HINT, fsm_text, teleop_help
from .camera import HeadCamera
from .terrain import TerrainCourses
from .viewer import destroy_viewer, set_viewer
from .velocity_policy import (VelocityPolicy, POLICY_PATH, DEPLOY_PATH, POLICY_SHA256,
                              DEPLOY_SHA256, UNITREE_RL_LAB_REVISION)


UNITREE = Path(LEGGED_GYM_ROOT_DIR)
URDF = UNITREE / "resources/robots/g1_description/g1_29dof.urdf"
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
LEGS = [f"{side}_{joint}_joint" for side in ("left", "right")
          for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]


class TeleopG1(G1Robot):
    """PhysX position drives with Unitree deployment gains on all 29 revolute joints."""
    def __init__(self, *args, extra=None, **kwargs):
        self.extra_course = extra
        super().__init__(*args, **kwargs)

    def render(self, sync_frame_time=True):
        # Closing the native viewer releases graphics resources; the experiment continues.
        try:
            super().render(sync_frame_time)
        except SystemExit:
            set_viewer(self, False)

    def close(self):
        destroy_viewer(self)
        self.gym.destroy_sim(self.sim)

    def create_sim(self):
        # Headless playback still needs a graphics device for the on-board camera.
        self.graphics_device_id = self.sim_device_id
        super().create_sim()

    def _create_ground_plane(self):
        super()._create_ground_plane()
        self.courses = TerrainCourses(self.gym, self.sim, gymapi, extra=self.extra_course)

    def _resample_commands(self, env_ids):
        # A terminal owns the target. The training environment ordinarily samples random velocities.
        pass

    def reset_idx(self, env_ids):
        # Keep a fallen robot in place for inspection. World.initialize() handles explicit resets.
        pass

    def _create_envs(self):
        super()._create_envs()
        # Force sensors must exist when PhysX prepares the GPU scene.
        self.gym.enable_actor_dof_force_sensors(self.envs[0], self.actor_handles[0])

    def _process_dof_props(self, props, env_id):
        props = super()._process_dof_props(props, env_id)
        self.policy = VelocityPolicy(self.dof_names)
        if not math.isclose(self.dt, self.policy.step_dt, rel_tol=1e-6):
            raise ValueError("The physics control period must match Unitree's deployment step_dt")
        props["driveMode"] = gymapi.DOF_MODE_POS
        props["stiffness"] = self.policy.kp
        props["damping"] = self.policy.kd
        props["armature"] = .01  # Unitree RL Lab G1 actuator reflected inertia
        self.cfg.init_state.default_joint_angles = dict(zip(self.dof_names, self.policy.default_pos.tolist()))
        self.cfg.control.stiffness = dict(zip(self.dof_names, self.policy.kp.tolist()))
        self.cfg.control.damping = dict(zip(self.dof_names, self.policy.kd.tolist()))
        return props

    def _init_buffers(self):
        super()._init_buffers()
        self.leg_indices = [self.dof_names.index(n) for n in LEGS]
        self.waist_indices = [self.dof_names.index(n) for n in WAIST]
        sensor = self.gym.acquire_dof_force_tensor(self.sim)
        self.joint_forces = gymtorch.wrap_tensor(sensor).view(1, self.num_dof)
        bodies = self.gym.get_actor_rigid_body_properties(self.envs[0], self.actor_handles[0])
        mass = self.dof_pos.new_tensor([body.mass for body in bodies])
        self.mass_fraction = (mass / mass.sum()).unsqueeze(1)
        self.body_com = self.dof_pos.new_tensor([[b.com.x, b.com.y, b.com.z] for b in bodies])
        self.support_offset = self.dof_pos.new_tensor([.0331, 0.])
        # Static leg torques for the unmodified 29-DOF URDF at the released
        # nominal pose; each foot supports half the mass at the sagittal COM.
        self.stand_bias = self.dof_pos.new_tensor([
            -.7080, -.4073, .1106, -3.9631, 5.5509, 0.,
            -.7080,  .4073, -.1106, -3.9631, 5.5509, 0.])

    def initialize(self, xy):
        self.dof_pos[:] = self.default_dof_pos
        self.dof_vel.zero_()
        self.root_states[:] = self.base_init_state
        self.root_states[0, 0:2] = self.root_states.new_tensor(xy)
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))
        self.gym.set_dof_state_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_state))
        for buf in (self.actions, self.last_actions, self.commands, self.episode_length_buf,
                    self.reset_buf, self.time_out_buf, self.last_root_vel, self.last_dof_vel):
            buf.zero_()
        self.base_lin_vel.zero_()
        self.base_ang_vel.zero_()
        self.projected_gravity[:] = self.gravity_vec
        self.max_episode_length = math.inf
        self.standing = True
        self.waist_reference = self.default_dof_pos[0, self.waist_indices].clone()
        self.target_pos = self.default_dof_pos.clone()
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        if self.viewer:
            x, y = xy
            self.set_camera([x + 2.2, y - 2.6, 1.45], [x + .15, y, .57])

    def step(self, targets):
        """Apply one 50 Hz position-target vector with four native 200 Hz PD steps."""
        self.target_pos = targets
        self.render()
        if self.standing:
            bodies = self.rigid_body_states_view[0]
            com = bodies[:, :3] + quat_rotate(bodies[:, 3:7], self.body_com)
            position = (com * self.mass_fraction).sum(0)
            velocity = (bodies[:, 7:10] * self.mass_fraction).sum(0)
            midpoint = bodies[self.feet_indices, :3].mean(0)
            heading = self.base_quat.clone()
            heading[:, :2] = 0
            heading /= heading.norm(dim=1, keepdim=True).clamp(min=1e-6)
            displacement = quat_rotate_inverse(heading, (position - midpoint).unsqueeze(0))[0, :2]
            speed = quat_rotate_inverse(heading, velocity.unsqueeze(0))[0, :2]
            balance = 135. * (displacement - self.support_offset) + 34. * speed
        for _ in range(self.cfg.control.decimation):
            drive = self.target_pos
            if self.standing:
                legs = self.leg_indices
                extra = (2.0 * self.p_gains[legs] * (self.default_dof_pos[:, legs] - self.dof_pos[:, legs])
                         + self.stand_bias)
                extra[:, 4::6] += (balance[0] + 65 * self.projected_gravity[:, 0] + 8 * self.base_lin_vel[:, 0]
                                   + 3 * self.base_ang_vel[:, 1]).unsqueeze(1)
                extra[:, 5::6] += (-balance[1] - 65 * self.projected_gravity[:, 1] - 8 * self.base_lin_vel[:, 1]
                                   + 3 * self.base_ang_vel[:, 0]).unsqueeze(1)
                drive = drive.clone()
                drive[:, legs] += extra / self.p_gains[legs]
            self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(drive.contiguous()))
            self.gym.simulate(self.sim)
            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        # Preview 4's DOF sensor includes constraint/contact forces. Report the
        # bounded implicit drive estimate separately from this net joint force.
        self.torques = torch.clip(self.p_gains * (drive - self.dof_pos) - self.d_gains * self.dof_vel,
                                  -self.torque_limits, self.torque_limits)
        self.rpy[:] = get_euler_xyz(self.base_quat)
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.check_termination()


class World:
    def __init__(self, env, terrain, options, epoch):
        self.env = env
        self.camera = HeadCamera(env)
        self.pose_epoch = epoch
        self.set_scene(terrain, **options)

    def set_scene(self, terrain, **options):
        self.truth = self.env.courses.select(terrain, **options)
        self.scene_options = dict(options)
        self.env.initialize(self.truth["spawn_xy_m"])
        self.env.policy.reset()
        self.controller = SessionController()
        self.controller.modes["8"] = ("fsm", 501, f"{ISAAC_501_LABEL} · 29관절 공개 보행 정책, 허리 3축 가동")
        self.pose_epoch += 1
        self.paused = False
        self.outcome = None
        self.brake_since = None
        self.applied = (0., 0., 0.)
        self.idle_method = "stand"
        # At startup (and explicit terrain reset), establish two-foot contact through physics.
        for _ in range(50):
            self.env.step(self.env.default_dof_pos)
            if self._detect_fall():
                break
        return self.status()

    @property
    def fsm_id(self):
        return self.controller.client.fsm_id

    def set_mode(self, mode):
        if mode != "walk":
            raise ValueError("Isaac Gym uses Unitree's 29-DOF velocity policy. Choose terrain flat, stairs or ramp.")
        return self.status()

    def key(self, key):
        if not isinstance(key, str) or len(key) != 1:
            raise ValueError("Expected one teleop key")
        ctl = self.controller
        pending = ctl.pending_key
        previous_fsm = self.fsm_id
        if key == "?":
            ctl.handle("\x1b")
            ctl.client.StopMove()
            message = teleop_help(engine="Isaac Gym")
        elif key == "f":
            ctl.handle(key)
            message = f"{fsm_text(self.status())} · {ctl.speed_summary()}"
        elif key in VELOCITY and self.paused:
            message = "일시정지 상태입니다. g1 resume 후 이동 키를 입력하세요."
        else:
            if key in ctl.modes or key in (" ", "k", "K", "\x1b"):
                ctl.client.StopMove()
            message = ctl.handle(key)
            if pending == "8" and ctl.confirmation == "confirmed":
                message = fsm_text(self.status())
            self._apply_stance(previous_fsm)
            if self.fsm_id == STANDBY and key in VELOCITY and pending is None:
                message = f"현재 모의 FSM {STANDBY}은 기립 대기입니다. {ISAAC_WALK_HINT}"
            if key in VELOCITY and ctl.moving_key == key and message:
                message = "Isaac Gym · 목표 vx={:.3f} vy={:.3f} yaw={:.3f}".format(*ctl.client.velocity)
        return {"message": message, "fsm_id": self.fsm_id, "moving_key": ctl.moving_key,
                "deadline": ctl.active_input_deadline, "pending_key": ctl.pending_key,
                "confirmation": ctl.confirmation, "command": list(ctl.client.velocity)}

    def _apply_stance(self, previous_fsm):
        if previous_fsm == STANDBY and self.fsm_id != STANDBY:
            self.env.waist_reference.zero_()
        if self.fsm_id == STANDBY:
            self.idle_method = "stand"

    def set_fsm_id(self, fsm_id):
        if type(fsm_id) is not int or fsm_id not in (STANDBY, 4, *GAIT_IDS):
            raise ValueError(f"Unsupported Isaac Gym FSM {fsm_id}")
        previous = self.fsm_id
        self.controller.close(force_stop=True)
        self.controller.client.SetFsmId(fsm_id)
        self._apply_stance(previous)
        return self.status()

    def set_balance_mode(self, balance_mode):
        if type(balance_mode) is not int:
            raise ValueError("Expected an integer balance mode")
        self.controller.client.SetBalanceMode(balance_mode)
        self.controller.close(force_stop=True)
        self.idle_method = "stand"
        return self.status()

    def set_velocity(self, vx, vy, yaw, duration):
        if any(type(v) not in (int, float) or not -1 <= v <= 1 for v in (vx, vy, yaw)):
            raise ValueError("Expected three finite velocity components in [-1,1]")
        if type(duration) not in (int, float) or not 0 < duration <= PULSE_SECONDS:
            raise ValueError(f"SDK velocity duration must be in (0, {PULSE_SECONDS}] seconds")
        if not any((vx, vy, yaw)):
            return self.stop()
        return self._move(vx, vy, yaw, duration)

    def move(self, vx, vy=0., yaw=0.):
        return self._move(vx, vy, yaw, PULSE_SECONDS)

    def _move(self, vx, vy, yaw, duration):
        if self.paused:
            raise ValueError("일시정지 상태입니다. g1 resume 후 이동 명령을 입력하세요.")
        if self.fsm_id not in GAIT_IDS:
            raise ValueError(f"현재 모의 FSM {self.fsm_id}에서 이동할 수 없습니다. {ISAAC_WALK_HINT}")
        if any(type(v) not in (int, float) or not -1 <= v <= 1 for v in (vx, vy, yaw)):
            raise ValueError("Expected three finite velocity components in [-1,1]")
        self.controller.close(force_stop=True)
        self.controller.client.SetVelocity(vx, vy, yaw, duration)
        return self.status()

    def set_waist(self, yaw, roll, pitch):
        """Set finite standing targets in radians; walking always owns all 29 targets."""
        if self.fsm_id != STANDBY or self.idle_method != "stand":
            raise ValueError("허리 자세 시험은 기립 대기(FSM 502, idle stand)에서 선택하세요.")
        values = (yaw, roll, pitch)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError("허리 목표 yaw, roll, pitch에 유한한 라디안 값을 입력하세요.")
        # Static balance trials use a small envelope inside the URDF joint limits.
        if any(abs(v) > limit for v, limit in zip(values, (.6, .20, .20))):
            raise ValueError("기립 시험 범위는 yaw ±0.60, roll·pitch ±0.20 rad입니다.")
        self.env.waist_reference.copy_(self.env.dof_pos.new_tensor(values))
        return self.status()

    def stop(self):
        self.controller.close(force_stop=True)
        return self.status()

    def pause(self):
        self.paused = True
        return self.stop()

    def resume(self):
        if self.outcome:
            raise ValueError("선택한 지형을 다시 열어 넘어진 로봇을 초기화하세요.")
        self.paused = False
        return self.status()

    def set_idle_controller(self, method):
        if method not in ("stand", "policy"):
            raise ValueError("idle stand 또는 idle policy를 사용하세요.")
        self.idle_method = method
        return self.status()

    def step(self):
        env = self.env
        if self.paused:
            env.render(sync_frame_time=False)
            return
        self.controller.tick()
        self.applied = tuple(float(v) for v in env.policy.clip_command(self.controller.client.velocity))
        env.commands[0, :3] = env.commands.new_tensor(self.applied)
        previous_stand = env.standing
        if self.idle_method == "policy" or any(self.applied):
            env.standing = False
            self.brake_since = None
        elif not env.standing:
            t = env.gym.get_sim_time(env.sim)
            if self.brake_since is None:
                self.brake_since = t
            if t - self.brake_since >= .2 and env.base_lin_vel[0, :2].norm().item() < .09:
                env.standing = True
                self.brake_since = None
        if env.standing:
            targets = env.default_dof_pos.clone()
            # Ramp a stance request to avoid impulsively throwing the upper-body mass.
            prior = env.target_pos[0, env.waist_indices]
            max_change = .45 * env.dt
            targets[0, env.waist_indices] = prior + (env.waist_reference - prior).clamp(-max_change, max_change)
        else:
            if previous_stand:
                env.policy.reset()
            raw = [buf[0].detach().cpu().numpy() for buf in
                   (env.base_ang_vel, env.projected_gravity, env.commands[:, :3], env.dof_pos, env.dof_vel)]
            targets = env.dof_pos.new_tensor(env.policy.targets(*raw)).unsqueeze(0)
        env.step(targets)
        self._detect_fall()

    def _detect_fall(self):
        env = self.env
        root = env.root_states[0]
        invalid = (~torch.isfinite(root).all() | (root[2] < .4)
                   | (env.projected_gravity[0, 2] > -.5) | env.reset_buf[0].bool())
        if invalid.item():
            self.outcome = "fall"
            self.paused = True
            self.controller.close(force_stop=True)
            return True
        return False

    def set_viewer(self, visible=True):
        set_viewer(self.env, visible)
        return self.status()

    def status(self):
        env = self.env
        root = env.root_states[0].tolist()
        return clean_json({"engine": "Isaac Gym", "mode": "walk", "paused": self.paused,
                "viewer_open": bool(env.viewer),
                "terrain": self.truth["terrain"], "course": self.truth,
                "fsm_id": self.fsm_id, "default_fsm_id": STANDBY, "run_fsm_id": LAB_RUN_FSM,
                "fsm_label": ISAAC_501_LABEL if self.fsm_id == 501 else self.controller.client.label,
                "fsm_emulated": True, "waist_dof_count": len(env.waist_indices), "policy_action_count": env.num_dof,
                "waist_position_rad": env.dof_pos[0, env.waist_indices].tolist(),
                "waist_target_rad": (env.waist_reference if env.standing else env.target_pos[0, env.waist_indices]).tolist(),
                "controller_backend": "isaacgym_pd_stand" if env.standing else "isaacgym_unitree_g1_29dof_onnx",
                "idle_controller": self.idle_method, "standing_hold": env.standing,
                "braking_to_stand": self.brake_since is not None, "pose_constrained": False,
                "pose_epoch": self.pose_epoch, "outcome": self.outcome, "joint_count": env.num_dof,
                "sim_time_s": env.gym.get_sim_time(env.sim), "base_position_m": root[:3],
                "base_orientation_wxyz": [root[6], *root[3:6]], "base_velocity_world_m_s": root[7:10],
                "base_angular_velocity_world_rad_s": root[10:13], "command": list(self.controller.client.velocity),
                "applied_command": list(self.applied)})

    def health(self):
        env = self.env
        joints = [{"name": n, "q_rad": q, "dq_rad_s": dq, "sim_actuator_torque_nm": drive,
                   "sim_net_joint_torque_nm": net}
                  for n, q, dq, drive, net in zip(env.dof_names, env.dof_pos[0].tolist(),
                                                  env.dof_vel[0].tolist(), env.torques[0].tolist(),
                                                  env.joint_forces[0].tolist())]
        return {"source": "isaacgym", "sim_time_s": env.gym.get_sim_time(env.sim), "joints": joints,
                "actuator_torque_source": "bounded_implicit_pd_estimate"}

    def capture_camera(self, runs_dir, name):
        return self.camera.capture(self, runs_dir, name)


def run_worker(channel, visible, terrain, options, epoch):
    """Own one PhysX foundation and its graphics context throughout this process."""
    args = get_args()
    if args.physics_engine != gymapi.SIM_PHYSX:
        raise ValueError("G1 playback requires PhysX")
    cfg, _ = task_registry.get_cfgs("g1")
    cfg.env.num_envs = 1
    cfg.asset.file = str(URDF)
    cfg.env.num_actions = 29
    cfg.noise.add_noise = False
    cfg.domain_rand.randomize_friction = cfg.domain_rand.randomize_base_mass = cfg.domain_rand.push_robots = False
    cfg.commands.heading_command = False
    set_seed(cfg.seed)
    params = parse_sim_params(args, {"sim": class_to_dict(cfg.sim)})
    env = TeleopG1(cfg, params, args.physics_engine, args.sim_device, True, extra=(terrain, options))
    try:
        with torch.no_grad():
            world = World(env, terrain, options, epoch)
            if visible:
                world.set_viewer(True)
            metadata = {"source": "isaacgym_physx", "physics_timestep_s_at_start": float(params.dt),
                        "clock": "sim_time_s is Isaac Gym scene time and may reset on scene replacement. wall_monotonic_ns is the server clock.",
                        "inputs": {"unitree_revision": revision(UNITREE), "policy_sha256": POLICY_SHA256,
                                   "policy_path": str(POLICY_PATH), "deploy_config": str(DEPLOY_PATH),
                                   "deploy_sha256": DEPLOY_SHA256, "unitree_rl_lab_revision": UNITREE_RL_LAB_REVISION,
                                   "urdf": str(URDF),
                                   "urdf_sha256": digest(URDF), "torch": str(torch.__version__), "cuda": torch.version.cuda}}
            print(f"Isaac Gym · PhysX GPU={params.physx.use_gpu} · pipeline={env.device} · {POLICY_PATH}", flush=True)
            channel.send(("ok", (metadata, world.status())))
            while True:
                name, args, fields = channel.recv()
                if name == "close":
                    break
                try:
                    if name == "set_scene" and not env.courses.installed(*args, **fields):
                        channel.send(("new_scene", world.status()))
                        continue
                    # Preview 4 permanently marks a WM-closed viewer as closed. A terminal
                    # hide/show only unmaps/maps the window and keeps the running world intact.
                    if (name == "set_viewer" and fields.get("visible") is True
                            and getattr(env, "viewer_native_closed", False)):
                        channel.send(("reopen", (world.truth["terrain"], world.scene_options, world.pose_epoch)))
                        continue
                    result = getattr(world, name)(*args, **fields)
                    channel.send(("ok", result))
                except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
                    channel.send(("error", str(error)))
    except EOFError:
        pass
    finally:
        channel.close()
        env.close()
