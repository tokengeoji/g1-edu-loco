# Author: Codex
"""Own the currently selected MuJoCo world; calls run on the simulator thread."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np

from simulation.monitoring.sim_state import actuator_joints, state_sample
from simulation.mujoco.terrain_depth import SIM_DIR, add_head_camera, build_scene
from simulation.mujoco.terrain_scene import add_terrain, terrain_options
from simulation.policy.rollout import DEFAULT_MODEL, DEFAULT_XML, StairPolicy, VirtualG1
from simulation.teleop.walk import G1Walk
from g1_teleop.control import GAIT_IDS, LAB_RUN_FSM, SPEED_LIMITS, VELOCITY
from .fsm import STANDBY, WALK_HINT, SessionController
from .standing import StandingController


def number(value):
    if type(value) not in (float, int) or not -mujoco.mjMAXVAL < value < mujoco.mjMAXVAL:
        raise ValueError("Expected a finite number in MuJoCo's numeric range.")
    return float(value)


class World:
    def __init__(self):
        self.controller = None
        self.pose_epoch = 0
        self.truth, self.settings = {"terrain": "flat", "ground_z_m": 0.0}, {}
        self.idle_controller = "stand"
        self.start_teleop()

    def _replace(self, mode, model, data, truth, settings, *, robot=None, controller=None, policy=None, stand=None):
        # Construct and validate the replacement before discarding the current world.
        joints = actuator_joints(model)
        if self.controller is not None and self.controller is not controller:
            self.controller.close(force_stop=True)
        self.model, self.data, self.truth, self.settings = model, data, truth, settings
        self.mode, self.robot, self.controller, self.policy = mode, robot, controller, policy
        self.stand = stand
        self.standing_hold = mode == "walk" and self.idle_controller == "stand"
        self.brake_started = None
        self.pose_epoch += 1
        self.initial_settle_s = float(data.time)
        self.joints = joints
        self.paused = mode != "walk"
        self.outcome = self.depth = None
        self.command = (0.0, 0.0, 0.0)
        self.last_contact = [-math.inf, -math.inf]
        self.landing_time = 0.0

    def set_scene(self, terrain, **settings):
        if terrain not in ("flat", "stairs", "ramp"):
            raise ValueError("terrain must be flat, stairs, or ramp")
        options = dict.fromkeys(("steps", "step_height", "step_depth", "slope_deg"))
        for key, value in settings.items():
            if key not in options:
                raise ValueError(f"Unknown terrain option: {key}")
            if key == "steps":
                if type(value) is not int or not 1 <= value <= 128:
                    raise ValueError("steps must be an integer from 1 to 128")
            else:
                value = number(value)
            options[key] = value
        options = terrain_options(SimpleNamespace(terrain=terrain, **options))
        count = options.get("steps", 4)
        stair_extent = max(options.get("step_height", .15), options.get("step_depth", .35)) * count
        if terrain == "stairs" and stair_extent >= mujoco.mjMAXVAL:
            raise ValueError("The selected staircase exceeds MuJoCo's numeric range.")
        if terrain == "ramp" and 1.4 * math.tan(math.radians(options.get("slope_deg", 12))) >= mujoco.mjMAXVAL:
            raise ValueError("The selected ramp exceeds MuJoCo's numeric range.")
        model, data, truth = build_scene(DEFAULT_XML, terrain, options)
        self._replace("scene", model, data, truth, options, controller=SessionController())
        return self.status()

    def set_mode(self, mode):
        if mode == self.mode:
            return self.status()
        if mode == "scene":
            return self.set_scene(self.truth["terrain"], **self.settings)
        if mode == "walk":
            return self.start_teleop()
        if mode == "policy":
            return self.start_policy()
        raise ValueError("mode must be scene, walk, or policy")

    def start_teleop(self, straight_speed=None, timed_velocity=False):
        if straight_speed is not None:
            straight_speed = number(straight_speed)
        if type(timed_velocity) is not bool:
            raise ValueError("timed_velocity must be a bool")
        controller = SessionController(straight_speed=straight_speed, timed_velocity=timed_velocity)
        return self._activate_walk(controller)

    def _activate_walk(self, controller):
        terrain = self.truth["terrain"]

        def configure(spec):
            # The flat-trained model fuses torso and head onto the pelvis. Translate the
            # camera mount by the neutral torso offset in the 29-joint Unitree MJCF.
            add_head_camera(spec, "pelvis", (0.095 - 0.0039635, 0, 0.39 + 0.035 + 0.019))
            if terrain != "flat":
                spec.delete(spec.geom("floor"))
                add_terrain(spec, terrain, **self.settings)

        walk = G1Walk(SIM_DIR / "vendor/unitree_rl_gym", configure_scene=configure)
        # Initial-condition setup only. From this point onwards both controllers
        # act solely through joint motor torques and free-base contact dynamics.
        walk.data.qpos[7:] = walk.rest
        mujoco.mj_forward(walk.model, walk.data)
        stand = StandingController(walk.model, walk.data, walk.rest)
        if self.idle_controller == "stand":
            for _ in range(50):
                stand.step()
        self._replace("walk", walk.model, walk.data, self.truth, self.settings, robot=walk,
                      controller=controller, stand=stand)
        return self.status()

    def start_policy(self, speed=.5):
        speed = number(speed)
        if speed < 0:
            raise ValueError("forward policy speed must be nonnegative")
        policy = StairPolicy(DEFAULT_MODEL)
        robot = VirtualG1(DEFAULT_XML, self.truth["terrain"], policy.cfg, self.settings, configure_scene=add_head_camera)
        self._replace("policy", robot.model, robot.data, robot.truth, self.settings, robot=robot, policy=policy)
        self.policy_speed = speed
        return self.status()

    def pause(self):
        if self.controller is not None:
            self.controller.close(force_stop=True)
        self.paused = True
        return self.status()

    def stop(self):
        if self.mode == "walk":
            self.controller.close(force_stop=True)
            return self.status()
        return self.pause()

    def resume(self):
        if self.mode == "scene":
            raise ValueError("Select walk or policy to advance the simulation.")
        if self.outcome is not None:
            raise ValueError(f"Run ended ({self.outcome}). Select a new scene or mode to restart.")
        self.paused = False
        return self.status()

    def _require_walk(self):
        if self.mode != "walk" or self.paused:
            raise ValueError("Select walk mode and resume before sending movement commands.")

    def key(self, key):
        if not isinstance(key, str) or len(key) != 1:
            raise ValueError("Expected one teleop key.")
        outcome = "processed"
        if key == "?":
            from .shell import teleop_help
            if self.controller:
                self.controller.handle("\x1b")
                self.controller.client.StopMove()
            message = teleop_help()
            outcome = "help"
        elif self.controller is None:
            if key in ("k", "K", " "):
                self.stop()
                message = "계단 정책 일시정지"
            elif key == "f":
                message = "독립적으로 실행되는 29관절 계단 정책입니다. 보행 FSM은 walk에서 사용하세요."
            else:
                raise ValueError("Select walk to use the keyboard FSM with the locomotion policy.")
        else:
            ctl = self.controller
            if key == "f":
                ctl.handle(key)
                message = f"현재 모의 FSM {self.fsm_id} ({ctl.client.label}) · " + ctl.speed_summary()
                outcome = "status"
            elif key in VELOCITY and self.fsm_id not in GAIT_IDS:
                # Dispatch the key so pending mode confirmation is cancelled exactly as on the robot.
                ctl.handle(key)
                message = f"현재 모의 FSM {self.fsm_id} · " + WALK_HINT
                outcome = "blocked"
            elif key in VELOCITY and self.paused:
                message = "일시정지 상태입니다. resume 후에 이동 키를 입력하세요."
                outcome = "blocked"
            else:
                before = self.fsm_id
                pending = ctl.pending_key
                if key in ctl.modes or key == "\x1b":
                    ctl.client.StopMove()  # Also cancel a direct SDK move from another terminal.
                message = ctl.handle(key)
                if key in ("\r", "\n"):
                    outcome = ctl.confirmation or ("expired" if pending else "no_pending")
                    if outcome == "confirmed" and ctl.modes[pending][:2] in (("balance", 0), ("fsm", STANDBY)):
                        self.idle_controller = "stand"
                elif key in ctl.modes:
                    outcome = "pending"
                elif key in VELOCITY:
                    outcome = "accepted" if ctl.moving_key == key else "blocked"
                elif key in SPEED_LIMITS:
                    outcome = "cancelled" if pending else "unsupported"
                if self.mode == "scene" and self.fsm_id in GAIT_IDS and self.fsm_id != before:
                    try:
                        self._activate_walk(ctl)
                    except Exception:
                        ctl.client.SetFsmId(before)
                        raise
                if key in VELOCITY and message and ctl.moving_key == key:
                    message = "모의 목표 vx={:.3f} vy={:.3f} m/s yaw={:.3f} rad/s".format(*ctl.client.velocity)
                elif message:
                    message = "[MuJoCo] " + message
        return {"message": message, "fsm_id": self.fsm_id, "key_outcome": outcome,
                "moving_key": self.controller.moving_key if self.controller else None,
                "deadline": self.controller.active_input_deadline if self.controller else None,
                "pending_key": self.controller.pending_key if self.controller else None,
                "command": self.status()["command"]}

    def move(self, vx, vy, yaw):
        self._require_walk()
        velocity = tuple(number(value) for value in (vx, vy, yaw))
        # The upstream RL Gym command ranges are +/-1 m/s per axis and +/-1 rad/s.
        if any(abs(value) > 1 for value in velocity):
            raise ValueError("walk expects |vx|, |vy| <= 1 m/s and |yaw| <= 1 rad/s")
        if any(velocity) and self.fsm_id not in GAIT_IDS:
            raise ValueError(f"현재 모의 FSM {self.fsm_id} · " + WALK_HINT)
        self.controller.close(force_stop=True)
        self.controller.client.Move(*velocity)
        return self.status()

    def set_idle_controller(self, method):
        if method not in ("stand", "policy"):
            raise ValueError("idle method must be stand (contact dynamics) or policy (raw RL at zero input)")
        self.idle_controller = method
        return self.status()

    @property
    def fsm_id(self):
        return self.controller.client.fsm_id if self.controller else None

    def step(self):
        """Advance one policy interval (20 ms) if a walk or policy is running."""
        if self.paused:
            return
        if self.mode == "walk":
            self.controller.tick()
            self.command = self.controller.client.applied_velocity
            was_standing = self.standing_hold
            if (self.idle_controller != "stand" and self.fsm_id != 802) or any(self.command):
                self.standing_hold = False
                self.brake_started = None
            elif not self.standing_hold:
                # The stepping robot needs to shed momentum and find support
                # before switching from the flat gait to the stationary torque controller.
                if self.brake_started is None:
                    self.brake_started = float(self.data.time)
                if (self.data.time - self.brake_started >= self.stand.BRAKE_MIN_S and
                        np.linalg.norm(self.data.qvel[:2]) < self.stand.CAPTURE_SPEED_M_S):
                    self.standing_hold = True
                    self.brake_started = None
            if self.standing_hold:
                self.stand.step()
            else:
                if was_standing:
                    # Reset the policy's action history, not the MuJoCo state.
                    self.robot.action.fill(0)
                    self.robot.target[:] = self.data.qpos[7:]
                    self.robot.counter = 0
                for _ in range(self.robot.config["control_decimation"]):
                    self.robot.step(self.command)
            mujoco.mj_forward(self.model, self.data)
            torso = self.model.body("pelvis").id
        else:
            self.command = (self.policy_speed if self.data.time >= 1.0 else 0.0, 0.0, 0.0)
            target, self.depth = self.robot.observe(self.policy, np.asarray(self.command))
            if self.robot.step(target) is False:
                self.outcome = "hardware_limit_exceeded"
                self.pause()
                return
            torso = self.robot.torso
        x, y, z = self.data.xpos[torso]
        upright = self.data.xmat[torso, 8]
        if not np.isfinite(self.data.qpos).all() or z < .40 or upright < .50:
            self.outcome = "fall"
        elif self.mode == "policy" and self.truth["terrain"] != "flat":
            for side in self.robot.landing_feet():
                self.last_contact[side] = self.data.time
            course = self.truth
            on_top = (course["finish_x_m"] <= x <= course["landing_end_x_m"] and
                      abs(y) < course["width_m"] / 2 and upright > .8 and z > course["landing_z_m"] + .5
                      and self.data.time - min(self.last_contact) < .5)
            self.landing_time = self.landing_time + .02 if on_top else 0.
            if self.landing_time >= .25:
                self.outcome = "landing_reached"
        if self.outcome is not None:
            self.pause()

    def status(self):
        velocity = np.empty(6)
        body = self.model.body("pelvis").id
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        command = self.controller.client.velocity if self.controller else (
            self.command if not self.paused else (0.0, 0.0, 0.0))
        backend = "static_scene_29dof" if self.mode == "scene" else "stair_onnx_29dof"
        if self.mode == "walk":
            backend = "pd_standing" if self.standing_hold else "unitree_rl_gym_12dof"
        return {"mode": self.mode, "paused": self.paused, "terrain": self.truth["terrain"],
                "fsm_id": self.fsm_id, "default_fsm_id": STANDBY, "run_fsm_id": LAB_RUN_FSM,
                "fsm_label": self.controller.client.label if self.controller else None,
                "fsm_emulated": self.controller is not None, "standing_hold": self.standing_hold,
                "braking_to_stand": self.brake_started is not None,
                "balance_mode": 0 if self.fsm_id in (500, 501) else None, "speed_mode": None,
                "controller_backend": backend, "idle_controller": self.idle_controller,
                "pose_constrained": self.mode == "scene", "pose_epoch": self.pose_epoch,
                "initial_settle_s": self.initial_settle_s, "applied_command": list(self.command),
                "course": dict(self.truth), "joint_count": len(self.joints), "outcome": self.outcome,
                "sim_time_s": float(self.data.time), "base_position_m": self.data.xpos[body].tolist(),
                "base_orientation_wxyz": self.data.xquat[body].tolist(),
                "base_angular_velocity_world_rad_s": velocity[:3].tolist(),
                "base_velocity_world_m_s": velocity[3:].tolist(), "command": list(command)}

    def health(self):
        return state_sample(self.data, self.joints)
