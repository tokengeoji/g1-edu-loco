# Author: Codex (IIC)
"""Run Unitree's 12-DOF G1 environment in NVIDIA Isaac Gym Preview 4."""
import math
from pathlib import Path

# Native bindings must load before importing torch.
from isaacgym import gymapi, gymtorch
import torch
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.g1.g1_env import G1Robot
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict, parse_sim_params, set_seed
from g1_teleop.control import GAIT_IDS, LAB_RUN_FSM, VELOCITY
from simulation.session.fsm import STANDBY, SessionController
from simulation.session.recording import clean_json, digest, revision
from simulation.session.shell import ISAAC_501_LABEL, ISAAC_WALK_HINT, fsm_text, teleop_help
from .camera import HeadCamera
from .terrain import TerrainCourses
from .viewer import destroy_viewer, set_viewer


UNITREE = Path(LEGGED_GYM_ROOT_DIR)
CHECKPOINT = UNITREE / "deploy/pre_train/g1/motion.pt"
URDF = UNITREE / "resources/robots/g1_description/g1_12dof.urdf"
EXPECTED_POLICY = "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d"
JOINTS = [f"{side}_{joint}_joint" for side in ("left", "right")
          for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]


class TeleopG1(G1Robot):
    """Keep Unitree's observations, action scaling, torque limits and decimated PhysX steps."""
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
        if self.dof_names != JOINTS:
            raise RuntimeError(f"Unexpected G1 policy joint order: {self.dof_names}")
        # Static gravity torques from the pinned URDF at default_dof_pos. Each foot carries
        # half the weight at the sagittal projection of the whole-body centre of mass.
        self.stand_bias = self.dof_pos.new_tensor([
            1.260517, -.378118, .102415, -1.498691, 7.135769, 0.,
            1.260517, .378118, -.102415, -1.498691, 7.135769, 0.])
        if self.viewer:
            x, y = xy
            self.set_camera([x + 2.2, y - 2.6, 1.45], [x + .15, y, .57])

    def _compute_torques(self, actions):
        if not self.standing:
            return super()._compute_torques(actions)
        torque = (3.0 * self.p_gains * (self.default_dof_pos - self.dof_pos)
                  - .8 * self.d_gains * self.dof_vel + self.stand_bias)
        torque[:, 4::6] += (65 * self.projected_gravity[:, 0] + 8 * self.base_lin_vel[:, 0]
                            + 3 * self.base_ang_vel[:, 1]).unsqueeze(1)
        torque[:, 5::6] += (-65 * self.projected_gravity[:, 1] - 8 * self.base_lin_vel[:, 1]
                            + 3 * self.base_ang_vel[:, 0]).unsqueeze(1)
        return torch.clip(torque, -self.torque_limits, self.torque_limits)


class World:
    def __init__(self, env, terrain, options, epoch):
        if digest(CHECKPOINT) != EXPECTED_POLICY:
            raise RuntimeError("Installed G1 motion.pt differs from Unitree's published checkpoint")
        self.env = env
        self.actor = torch.jit.load(str(CHECKPOINT), map_location=env.device).eval()
        self.camera = HeadCamera(env)
        self.pose_epoch = epoch
        self.set_scene(terrain, **options)

    def set_scene(self, terrain, **options):
        self.truth = self.env.courses.select(terrain, **options)
        self.scene_options = dict(options)
        self.env.initialize(self.truth["spawn_xy_m"])
        self.actor.reset_memory()
        self.controller = SessionController()
        self.controller.modes["8"] = ("fsm", 501, f"{ISAAC_501_LABEL} · 다리 12축, 허리 고정(가동 0축)")
        self.pose_epoch += 1
        self.paused = False
        self.outcome = None
        self.brake_since = None
        self.applied = (0., 0., 0.)
        self.idle_method = "stand"
        # At startup (and explicit terrain reset), establish two-foot contact through physics.
        for _ in range(50):
            self.env.step(torch.zeros_like(self.env.actions))
            if self._detect_fall():
                break
        return self.status()

    @property
    def fsm_id(self):
        return self.controller.client.fsm_id

    def set_mode(self, mode):
        if mode != "walk":
            raise ValueError("Isaac Gym uses Unitree's 12-DOF walk policy. Choose terrain flat, stairs or ramp.")
        return self.status()

    def key(self, key):
        if not isinstance(key, str) or len(key) != 1:
            raise ValueError("Expected one teleop key")
        ctl = self.controller
        pending = ctl.pending_key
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
            if self.fsm_id == STANDBY:
                self.idle_method = "stand"
                if key in VELOCITY and pending is None:
                    message = f"현재 모의 FSM {STANDBY}은 기립 대기입니다. {ISAAC_WALK_HINT}"
            if key in VELOCITY and ctl.moving_key == key and message:
                message = "Isaac Gym · 목표 vx={:.3f} vy={:.3f} yaw={:.3f}".format(*ctl.client.velocity)
        return {"message": message, "fsm_id": self.fsm_id, "moving_key": ctl.moving_key,
                "deadline": ctl.active_input_deadline, "pending_key": ctl.pending_key,
                "confirmation": ctl.confirmation, "command": list(ctl.client.velocity)}

    def move(self, vx, vy=0., yaw=0.):
        if self.paused:
            raise ValueError("일시정지 상태입니다. g1 resume 후 이동 명령을 입력하세요.")
        if self.fsm_id not in GAIT_IDS:
            raise ValueError(f"현재 모의 FSM {self.fsm_id}에서 이동할 수 없습니다. {ISAAC_WALK_HINT}")
        if any(type(v) not in (int, float) or not -1 <= v <= 1 for v in (vx, vy, yaw)):
            raise ValueError("Expected three finite velocity components in [-1,1]")
        self.controller.close(force_stop=True)
        self.controller.client.Move(vx, vy, yaw)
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
        self.applied = self.controller.client.velocity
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
            actions = torch.zeros_like(env.actions)
        else:
            if previous_stand:
                self.actor.reset_memory()
                env.actions.zero_()
                env.episode_length_buf.zero_()
                env.phase.zero_()
            # Include the current command before evaluating Unitree's network this tick.
            env.compute_observations()
            actions = self.actor(env.obs_buf)
        env.step(actions)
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
                "fsm_emulated": True, "waist_dof_count": 0,
                "controller_backend": "isaacgym_pd_stand" if env.standing else "isaacgym_unitree_g1_lstm",
                "idle_controller": self.idle_method, "standing_hold": env.standing,
                "braking_to_stand": self.brake_since is not None, "pose_constrained": False,
                "pose_epoch": self.pose_epoch, "outcome": self.outcome, "joint_count": env.num_dof,
                "sim_time_s": env.gym.get_sim_time(env.sim), "base_position_m": root[:3],
                "base_orientation_wxyz": [root[6], *root[3:6]], "base_velocity_world_m_s": root[7:10],
                "base_angular_velocity_world_rad_s": root[10:13], "command": list(self.controller.client.velocity),
                "applied_command": list(self.applied)})

    def health(self):
        env = self.env
        joints = [{"name": n, "q_rad": q, "dq_rad_s": dq, "sim_actuator_torque_nm": tau}
                  for n, q, dq, tau in zip(env.dof_names, env.dof_pos[0].tolist(),
                                           env.dof_vel[0].tolist(), env.torques[0].tolist())]
        return {"source": "isaacgym", "sim_time_s": env.gym.get_sim_time(env.sim), "joints": joints}

    def capture_camera(self, runs_dir, name):
        return self.camera.capture(self, runs_dir, name)


def run_worker(channel, visible, terrain, options, epoch):
    """Own one PhysX foundation and its graphics context throughout this process."""
    args = get_args()
    if args.physics_engine != gymapi.SIM_PHYSX:
        raise ValueError("G1 playback requires PhysX")
    cfg, _ = task_registry.get_cfgs("g1")
    cfg.env.num_envs = 1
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
                        "inputs": {"unitree_revision": revision(UNITREE), "policy_sha256": EXPECTED_POLICY,
                                   "urdf_sha256": digest(URDF), "torch": str(torch.__version__), "cuda": torch.version.cuda}}
            print(f"Isaac Gym · PhysX GPU={params.physx.use_gpu} · pipeline={env.device} · {CHECKPOINT}", flush=True)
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
