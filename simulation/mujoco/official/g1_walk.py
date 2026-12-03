# Author: Codex (IIC)
"""Run Unitree RL Lab's 29-joint G1 velocity policy in the editable MuJoCo scene."""
import argparse
from collections import deque
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import threading
import time
import uuid

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
import yaml

# The SDK motor order is also used by the real G1 telemetry reader.
WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "src"))
from g1_teleop.__main__ import TerminalKeys, keyboard_terminal
from g1_teleop.control import MAX_STRAIGHT_SPEED, PULSE_SECONDS, SPEED_FACTORS, VELOCITY
from g1stairs.monitoring.telemetry import JOINT_NAMES

SCENE = WORKSPACE / "runs/g1-edu-29/scene.xml"
POLICY_DIR = Path("/opt/unitree_g1_velocity")
CAPTURE_DIR = WORKSPACE / "runs/g1-edu-29/captures"
SOCKET = "\0" + os.environ.get("G1_EDU_SIM_SOCKET", "g1-edu-29-" + str(os.getuid()))
OBS_NAMES = ("base_ang_vel", "projected_gravity", "velocity_commands",
             "joint_pos_rel", "joint_vel_rel", "last_action")


class Walker:
    def __init__(self, scene):
        self.model = model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = data = mujoco.MjData(model)
        if model.nu != 29:
            raise ValueError(f"Expected 29 actuators, got {model.nu} in {scene}")
        weights = (POLICY_DIR / "policy.onnx").read_bytes()
        config = (POLICY_DIR / "deploy.yaml").read_bytes()
        if (hashlib.sha256(weights).hexdigest() != "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f" or
                hashlib.sha256(config).hexdigest() != "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"):
            raise ValueError("Policy or deploy.yaml differs from the pinned Unitree RL Lab release")
        cfg = yaml.safe_load(config)
        self.period = cfg["step_dt"]
        self.substeps = round(self.period / model.opt.timestep)
        if self.substeps < 1 or not np.isclose(self.substeps * model.opt.timestep, self.period):
            raise ValueError("The policy period must be a multiple of the scene timestep")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(weights, sess_options=options, providers=["CPUExecutionProvider"])

        # Config gains are in HG motor order. Actions and observed joints are in ONNX order.
        motor_ids = np.array([model.actuator(name + "_joint").id for name in JOINT_NAMES])
        self.motors = motor_ids[cfg["joint_ids_map"]]
        joint_ids = model.actuator_trnid[self.motors, 0]
        self.q = model.jnt_qposadr[joint_ids]
        self.v = model.jnt_dofadr[joint_ids]
        self.pelvis = model.body("pelvis").id
        self.default = np.array(cfg["default_joint_pos"], dtype=np.float32)
        actions = cfg["actions"]["JointPositionAction"]
        self.offset = np.asarray(actions["offset"])
        self.scale = np.asarray(actions["scale"])
        self.obs_scale = [np.asarray(cfg["observations"][name]["scale"], dtype=np.float32) for name in OBS_NAMES]
        self.history = [deque(maxlen=cfg["observations"][name]["history_length"]) for name in OBS_NAMES]
        ranges = cfg["commands"]["base_velocity"]["ranges"]
        self.limits = np.array([ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        self.command = np.zeros(3)
        self.standing = True
        self.brake_since = 0.0
        self.action = np.zeros(29, dtype=np.float32)

        # MuJoCo position servos integrate velocity feedback implicitly, including wrists.
        # Joint actuator force limits continue to apply to their full PD torque.
        kp, kd = np.asarray(cfg["stiffness"]), np.asarray(cfg["damping"])
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.actuator_biastype[motor_ids] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[motor_ids, 0] = kp
        model.actuator_biasprm[motor_ids, 1] = -kp
        model.actuator_biasprm[motor_ids, 2] = -kd
        data.qpos[self.q] = self.default
        data.ctrl[self.motors] = self.default
        mujoco.mj_forward(model, data)

        # Neutral standing uses motor torque and floor contacts with a free base.
        # Split the static weight between both feet through the sagittal COM.
        self.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.floor = model.geom("floor").id
        self.legs = motor_ids[:12]
        self.pitch = motor_ids[[4, 10]]
        self.roll = motor_ids[[5, 11]]
        self.enter_stance()

    def enter_stance(self):
        model, data = self.model, self.data
        model.actuator_gainprm[self.legs, 0] *= 3
        model.actuator_biasprm[self.legs, 1:3] *= 3
        self.stand_ctrl = np.zeros(model.nu)
        self.stand_ctrl[self.motors] = data.qpos[self.q]
        neutral_torque = data.qfrc_bias[self.v].copy()
        weight = -model.opt.gravity[2] * model.body_subtreemass[self.pelvis]
        jac = np.empty((3, model.nv))
        rotation = data.xmat[self.pelvis].reshape(3, 3)
        midpoint = data.xpos[self.feet].mean(axis=0)
        self.support_offset = (rotation.T @ (data.subtree_com[self.pelvis] - midpoint))[:2]
        for foot in self.feet:
            support = data.xpos[foot].copy()
            support[:2] += data.subtree_com[self.pelvis, :2] - midpoint[:2]
            support[2] = 0
            mujoco.mj_jac(model, data, jac, None, support, foot)
            neutral_torque -= jac[2, self.v] * (weight / 2)
        self.stand_ctrl[self.motors] += neutral_torque / model.actuator_gainprm[self.motors, 0]
        self.standing = True

    def move(self, velocity):
        values = np.asarray(velocity, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("Expected finite forward, left and yaw speeds")
        if self.command.any() and not values.any():
            self.brake_since = self.data.time
        if self.standing and values.any():
            self.model.actuator_gainprm[self.legs, 0] /= 3
            self.model.actuator_biasprm[self.legs, 1:3] /= 3
            self.standing = False
            self.action.fill(0)
            for history in self.history:
                history.clear()
        self.command[:] = np.clip(values, self.limits[:, 0], self.limits[:, 1])

    def walk_targets(self):
        d = self.data
        # Free-joint angular velocity is body-local in MuJoCo. R maps body to world.
        gravity = -d.xmat[self.pelvis].reshape(3, 3)[2]
        terms = (d.qvel[3:6], gravity, self.command, d.qpos[self.q] - self.default,
                 d.qvel[self.v], self.action)
        for history, scale, term in zip(self.history, self.obs_scale, terms):
            sample = np.asarray(term, dtype=np.float32) * scale
            if not history:
                history.extend([sample] * history.maxlen)
            else:
                history.append(sample)
        obs = np.concatenate([np.concatenate(history) for history in self.history])
        self.action = self.session.run(["actions"], {"obs": obs[None, :]})[0][0]
        d.ctrl[self.motors] = self.offset + self.action * self.scale

    def step(self):
        m, d = self.model, self.data
        if not self.standing and not self.command.any() and d.time - self.brake_since >= 1.0:
            if np.linalg.norm(d.qvel[:2]) < .1:
                grounded = {m.geom_bodyid[g] for pair in d.contact.geom if self.floor in pair
                            for g in pair if g != self.floor}
                if all(foot in grounded for foot in self.feet):
                    self.enter_stance()
        if self.standing:
            rotation = d.xmat[self.pelvis].reshape(3, 3)
            velocity = rotation.T @ d.qvel[:3]
            mujoco.mj_subtreeVel(m, d)
            midpoint = d.xpos[self.feet].mean(axis=0)
            displacement = (rotation.T @ (d.subtree_com[self.pelvis] - midpoint))[:2] - self.support_offset
            balance = 135 * displacement + 34 * (rotation.T @ d.subtree_linvel[self.pelvis])[:2]
            pitch = balance[0] - 65 * rotation[2, 0] + 8 * velocity[0] + 3 * d.qvel[4]
            roll = -balance[1] + 65 * rotation[2, 1] - 8 * velocity[1] + 3 * d.qvel[3]
            d.ctrl[:] = self.stand_ctrl
            d.ctrl[self.pitch] += pitch / m.actuator_gainprm[self.pitch, 0]
            d.ctrl[self.roll] += roll / m.actuator_gainprm[self.roll, 0]
        else:
            self.walk_targets()
        mujoco.mj_step(m, d, nstep=self.substeps)
        # mj_step integrates qpos after its final forward pass (including camera poses).
        mujoco.mj_forward(m, d)

    def status(self):
        return {"time_s": round(self.data.time, 3), "pelvis_xyz_m": self.data.qpos[:3].tolist(),
                "command": self.command.tolist(), "actuators": self.model.nu,
                "controller": "stand" if self.standing else "velocity/v0"}


def control_socket():
    return socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)


def teleop_connected():
    with control_socket() as probe:
        try:
            probe.connect(SOCKET + "-teleop")
        except ConnectionRefusedError:
            return False
        return True


def client(action, **fields):
    with control_socket() as peer:
        peer.bind("\0g1-edu-client-" + uuid.uuid4().hex)
        peer.settimeout(15)
        try:
            peer.sendto(json.dumps({"action": action, **fields}).encode(), SOCKET)
        except ConnectionRefusedError as exc:
            raise RuntimeError("먼저 첫 번째 터미널에서 g1-sim을 실행하세요.") from exc
        reply = json.loads(peer.recv(256 * 1024))
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]


def handle_request(server, walker, model_path):
    try:
        packet, address = server.recvfrom(8192)
    except BlockingIOError:
        return False
    try:
        request = json.loads(packet)
        action = request["action"]
        if action == "move":
            walker.move(request["velocity"])
            walker.last_command_time = time.monotonic()
            result = walker.status()
        elif action == "pose":
            d = walker.data
            result = {"model": str(model_path), "time_s": d.time, "qpos": d.qpos.tolist(),
                      "mocap_pos": d.mocap_pos.tolist(), "mocap_quat": d.mocap_quat.tolist()}
        elif action == "capture":
            from sensor_module import is_running
            from g1_sensors import capture
            for sensor in ("camera", "lidar"):
                if not is_running(sensor, str(model_path)):
                    raise RuntimeError(f"동기 캡처에는 두 센서가 필요합니다. 별도 터미널에서 g1 {sensor} start를 실행하세요.")
            result = str(capture(walker.model, walker.data, CAPTURE_DIR))
        elif action == "status":
            from sensor_module import is_running
            result = walker.status()
            result.update(teleop_active=teleop_connected(), camera_active=is_running("camera", str(model_path)),
                          lidar_active=is_running("lidar", str(model_path)))
        else:
            raise ValueError(f"Unsupported simulator command {action}")
        response = {"result": result}
    except (TypeError, KeyError, ValueError, RuntimeError, OSError) as exc:
        response = {"error": str(exc)}
    try:
        server.sendto(json.dumps(response, allow_nan=False).encode(), address)
    except OSError:
        pass  # The requesting client may already have closed.
    return True


def serve(scene, headless):
    with control_socket() as server, tempfile.TemporaryDirectory(prefix="g1-mujoco-model-") as tmp:
        try:
            server.bind(SOCKET)
        except OSError as exc:
            raise RuntimeError("이 컨테이너에서 g1-sim이 이미 실행 중입니다.") from exc
        server.setblocking(False)
        walker = Walker(scene)
        # Each publisher reads the exact mesh and scene loaded by this running
        # simulator, even when the editable XML changes before its next restart.
        model_path = Path(tmp) / "scene.mjb"
        mujoco.mj_saveModel(walker.model, str(model_path))
        walker.last_command_time = time.monotonic()
        window = nullcontext() if headless else mujoco.viewer.launch_passive(walker.model, walker.data)
        try:
            with window as viewer:
                if viewer is not None:
                    viewer.cam.lookat[:] = [0, 0, .75]
                    viewer.cam.distance = 2.6
                print("G1 EDU 29 DoF · stand · g1 teleop\n"
                      "센서 대기 · 별도 터미널에서 g1 camera start 또는 g1 lidar start", flush=True)
                next_tick = time.monotonic()
                while viewer is None or viewer.is_running():
                    # Drain simultaneous sensor and operator requests at the same
                    # simulation time while keeping a bounded amount of I/O per step.
                    for _ in range(16):
                        if not handle_request(server, walker, model_path):
                            break
                    if walker.command.any() and time.monotonic() - walker.last_command_time > PULSE_SECONDS:
                        walker.move([0, 0, 0])
                    walker.step()
                    if viewer is not None:
                        viewer.sync()
                    next_tick = max(next_tick + walker.period, time.monotonic())
                    time.sleep(max(0, next_tick - time.monotonic()))
        finally:
            # Wait for the MuJoCo 3.2.3 GLFW render thread before Python exits.
            for thread in threading.enumerate():
                if getattr(thread, "_target", None) is mujoco.viewer._launch_internal:
                    thread.join()


def teleop(robot_keys):
    if not sys.stdin.isatty():
        raise ValueError("Use an interactive terminal for teleop (docker exec -it)")
    keys = VELOCITY if robot_keys else {
        "w": (.4, 0, 0), "s": (-.3, 0, 0), "a": (0, .3, 0),
        "d": (0, -.3, 0), "z": (0, 0, .2), "c": (0, 0, -.2)}
    help_text = ("i/, 전후 · j/l 회전 · J/L 옆걸음 · 방향키 · k/Space 정지 · "
                 "q/z 전체, w/x 선속도, e/c 회전 배율 · f 상태 · Ctrl+C 종료"
                 if robot_keys else
                 "W/S 전후 · A/D 좌우 · Z/C 회전 · Space 정지 · Q 종료")

    def end_session(signum, frame):
        raise KeyboardInterrupt

    client("status")
    with control_socket() as session:
        try:
            session.bind(SOCKET + "-teleop")
        except OSError as exc:
            raise RuntimeError("이 시뮬레이터에 이미 텔레옵이 연결돼 있습니다.") from exc
        fd = sys.stdin.fileno()
        terminal = TerminalKeys()
        previous_key = None
        linear_scale = turn_scale = 1.0
        print(help_text, flush=True)
        try:
            with keyboard_terminal(fd, end_session):
                while True:
                    key = terminal.read_from(fd, previous_key) if robot_keys else sys.stdin.read(1).lower()
                    if key in ("", TerminalKeys.exit_key) or (not robot_keys and key == "q"):
                        break
                    if key in keys:
                        vx, vy, yaw = keys[key]
                        vx, vy, yaw = vx * linear_scale, vy * linear_scale, yaw * turn_scale
                        if robot_keys and not vy and not yaw:
                            vx = max(-MAX_STRAIGHT_SPEED, min(MAX_STRAIGHT_SPEED, vx))
                        reply = client("move", velocity=[vx, vy, yaw])
                        print("속도 명령", reply["command"], flush=True)
                    elif key in (" ", "k", "K", "\x1b"):
                        client("move", velocity=[0, 0, 0])
                    elif robot_keys and key in SPEED_FACTORS:
                        linear, turn = SPEED_FACTORS[key]
                        linear_scale = max(.5, min(2., linear_scale * linear))
                        turn_scale = max(.5, min(2., turn_scale * turn))
                        print(f"선속도 {linear_scale:g}배 · 회전 {turn_scale:g}배", flush=True)
                    elif robot_keys and key == "f":
                        print(client("status"), flush=True)
                    elif robot_keys and key == "?":
                        print(help_text, flush=True)
                    elif robot_keys and key in "0123456789v":
                        print("이 시뮬레이터는 stand와 velocity/v0 제어기를 사용합니다.", flush=True)
                    previous_key = key if key in keys else None
        finally:
            client("move", velocity=[0, 0, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="serve", choices=("serve", "teleop", "teleop-real", "capture", "status"))
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.action == "serve":
        serve(args.scene, args.headless)
    elif args.action in ("teleop", "teleop-real"):
        teleop(robot_keys=args.action == "teleop-real")
    else:
        result = client(args.action)
        print(result if isinstance(result, str) else json.dumps(result))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"g1-sim: {exc}")
