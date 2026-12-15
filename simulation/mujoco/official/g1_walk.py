# Author: Codex (IIC)
"""Serve the G1 EDU scene, its sensors and the PC2 SDK endpoints."""
import argparse
from collections import deque
from contextlib import closing, nullcontext
import fcntl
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
import yaml

# The SDK motor order is also used by the real G1 telemetry reader.
WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "src"))
from g1_teleop.__main__ import LIVE_LOCK
from g1_teleop.control import PULSE_SECONDS
from g1stairs.monitoring.telemetry import JOINT_NAMES

POLICY_DIR = Path("/opt/unitree_g1_velocity")
CAPTURE_DIR = WORKSPACE / "runs/g1-unitree-29/captures"
SOCKET = "\0" + os.environ.get("G1_EDU_SIM_SOCKET", "g1-edu-29-" + str(os.getuid()))
OBS_NAMES = ("base_ang_vel", "projected_gravity", "velocity_commands",
             "joint_pos_rel", "joint_vel_rel", "last_action")


class Walker:
    """Previous Python controller retained for replaying the archived direction trials."""

    def __init__(self, scene):
        import onnxruntime as ort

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
        self.hg_motors = motor_ids
        sdk_joints = model.actuator_trnid[motor_ids, 0]
        self.hg_q = model.jnt_qposadr[sdk_joints]
        self.hg_v = model.jnt_dofadr[sdk_joints]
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
        self.kp, self.kd = np.asarray(cfg["stiffness"]), np.asarray(cfg["damping"])
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.actuator_biastype[motor_ids] = mujoco.mjtBias.mjBIAS_AFFINE

        # Neutral standing uses motor torque and floor contacts with a free base.
        # Split the static weight between both feet through the sagittal COM.
        self.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.floor = model.geom("floor").id
        self.legs = motor_ids[:12]
        self.pitch = motor_ids[[4, 10]]
        self.roll = motor_ids[[5, 11]]
        self.waist = motor_ids[12:15]
        self.postures = self.posture_targets()
        self.epoch_ns = time.time_ns()
        self.reset()

    def set_gains(self, position=True, damping=True, leg_scale=1.0):
        model, ids = self.model, self.hg_motors
        model.actuator_gainprm[ids, 0] = self.kp if position else 0
        model.actuator_biasprm[ids, 1] = -self.kp if position else 0
        model.actuator_biasprm[ids, 2] = -self.kd if damping else 0
        model.actuator_gainprm[self.legs, 0] *= leg_scale
        model.actuator_biasprm[self.legs, 1:3] *= leg_scale

    def reset(self):
        # A developer-requested scene reset is separate from every robot RPC.
        # Keep sensor time monotonic across this explicit repositioning.
        data = self.data
        elapsed = data.time
        mujoco.mj_resetData(self.model, data)
        data.time = elapsed
        data.qpos[self.q] = self.default
        data.ctrl[self.motors] = self.default
        self.command.fill(0)
        self.command_deadline = 0
        self.fsm_id = 501
        self.set_gains()
        mujoco.mj_forward(self.model, data)
        self.enter_stance()

    def support_torque(self, data):
        model = self.model
        neutral_torque = data.qfrc_bias[self.v].copy()
        weight = -model.opt.gravity[2] * model.body_subtreemass[self.pelvis]
        jac = np.empty((3, model.nv))
        midpoint = data.xpos[self.feet].mean(axis=0)
        for foot in self.feet:
            support = data.xpos[foot].copy()
            support[:2] += data.subtree_com[self.pelvis, :2] - midpoint[:2]
            support[2] = 0
            mujoco.mj_jac(model, data, jac, None, support, foot)
            neutral_torque -= jac[2, self.v] * (weight / 2)
        return neutral_torque

    def posture_targets(self):
        # Evaluate the gravity load at each stationary target. A falling body's
        # instantaneous velocity and bias torque do not define a standing pose.
        self.set_gains(leg_scale=9)
        reference = mujoco.MjData(self.model)
        delta = np.zeros(self.model.nu)
        delta[self.hg_motors[[0, 6]]] = -.65     # hips
        delta[self.hg_motors[[3, 9]]] = 1.30     # knees
        delta[self.hg_motors[[4, 10]]] = -.65    # ankles
        targets = {}
        for fsm_id, q in ((4, self.default), (2, self.default + delta[self.motors])):
            reference.qpos[self.q] = q
            mujoco.mj_forward(self.model, reference)
            targets[fsm_id] = q + self.support_torque(reference) / self.model.actuator_gainprm[self.motors, 0]
        return targets

    def enter_stance(self):
        model, data = self.model, self.data
        self.set_gains(leg_scale=3)
        self.stand_ctrl = np.zeros(model.nu)
        self.stand_ctrl[self.motors] = data.qpos[self.q] + self.support_torque(data) / model.actuator_gainprm[self.motors, 0]
        midpoint = data.xpos[self.feet].mean(axis=0)
        rotation = data.xmat[self.pelvis].reshape(3, 3)
        self.support_offset = (rotation.T @ (data.subtree_com[self.pelvis] - midpoint))[:2]
        self.standing = True

    def begin_walk(self):
        self.set_gains()
        self.standing = False
        self.action.fill(0)
        for history in self.history:
            history.clear()

    def move(self, velocity, duration=PULSE_SECONDS):
        values = np.asarray(velocity, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("Expected finite forward, left and yaw speeds")
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Expected a positive finite velocity duration")
        if values.any() and self.fsm_id != 501:
            raise ValueError("501 허리 3자유도 보행을 선택한 후 속도를 요청하세요.")
        if self.command.any() and not values.any():
            self.brake_since = self.data.time
        if self.standing and values.any():
            self.begin_walk()
        self.command[:] = np.clip(values, self.limits[:, 0], self.limits[:, 1])
        self.command_deadline = time.monotonic() + duration

    def set_fsm(self, fsm_id):
        if fsm_id not in (0, 1, 2, 4, 501):
            raise ValueError(f"FSM {fsm_id}: 이 시뮬레이터에 해당 제어기가 없습니다.")
        if self.fsm_id == fsm_id:
            return
        d = self.data
        if fsm_id in (2, 4, 501) and (d.qpos[2] < .42 or d.xmat[self.pelvis, 8] < .7):
            raise ValueError("넘어진 상태에서 일어나기는 구현되지 않았습니다. g1-sim reset으로 장면을 초기화하세요.")
        previous_fsm = self.fsm_id
        self.move([0, 0, 0])
        self.fsm_id = fsm_id
        if fsm_id in (0, 1):
            self.standing = False
            self.set_gains(position=False, damping=(fsm_id == 1))
            d.ctrl.fill(0)
        elif fsm_id == 501:
            self.enter_stance()
            d.ctrl[:] = self.stand_ctrl
        else:
            # Lock stand and position squat use a fixed joint-space trajectory;
            # neither supplies the walking controller's ankle balance feedback.
            self.set_gains(leg_scale=9)
            # Preserve the previous applied torque through the servo gain change.
            # Starting at the measured angle alone abruptly unloads a bent knee.
            kp = self.model.actuator_gainprm[self.motors, 0]
            kd = -self.model.actuator_biasprm[self.motors, 2]
            self.posture_start = d.qpos[self.q].copy()
            if previous_fsm not in (0, 1):
                self.posture_start += (d.qfrc_actuator[self.v] + kd * d.qvel[self.v]) / kp
            d.ctrl[self.motors] = self.posture_start
            self.posture_at = d.time
        mujoco.mj_forward(self.model, d)

    def set_balance(self, mode):
        if self.fsm_id != 501 or mode != 0:
            raise ValueError("501의 자동 정지(0)만 지원합니다. 상시 제자리걸음(1) 제어기는 없습니다.")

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
        if (self.fsm_id == 501 and not self.standing
                and not self.command.any() and d.time - self.brake_since >= 1.0):
            if np.linalg.norm(d.qvel[:2]) < .1:
                grounded = {m.geom_bodyid[g] for pair in d.contact.geom if self.floor in pair
                            for g in pair if g != self.floor}
                if all(foot in grounded for foot in self.feet):
                    self.enter_stance()
        if self.fsm_id in (2, 4):
            fraction = min(1., (d.time - self.posture_at) / 1.5)
            blend = fraction * fraction * (3 - 2 * fraction)
            d.ctrl[self.motors] = self.posture_start + blend * (self.postures[self.fsm_id] - self.posture_start)
        elif self.fsm_id == 501 and self.standing:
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
        elif self.fsm_id == 501:
            self.walk_targets()
        mujoco.mj_step(m, d, nstep=self.substeps)
        # mj_step integrates qpos after its final forward pass (including camera poses).
        mujoco.mj_forward(m, d)

    def status(self):
        controller = {0: "zero-torque", 1: "damping", 2: "position-squat", 4: "lock-stand"}.get(
            self.fsm_id, "stand" if self.standing else "velocity/v0")
        return {"time_s": round(self.data.time, 3), "pelvis_xyz_m": self.data.qpos[:3].tolist(),
                "command": self.command.tolist(), "actuators": self.model.nu,
                "controller": controller, "fsm_id": self.fsm_id, "fsm_mode": int(controller == "velocity/v0"),
                "balance_mode": 0,
                "waist_q_rad": self.data.qpos[self.hg_q[12:15]].tolist(),
                "waist_target_rad": self.data.ctrl[self.waist].tolist() if self.fsm_id not in (0, 1) else None}

    def lowstate(self):
        d = self.data
        omega = d.sensor("imu-pelvis-angular-velocity").data
        rotation = d.xmat[self.pelvis].reshape(3, 3)
        return {"time_s": d.time, "stamp_ns": self.epoch_ns + round(d.time * 1e9),
                "fsm_id": self.fsm_id, "fsm_mode": int(self.fsm_id == 501 and not self.standing),
                "q": d.qpos[self.hg_q].tolist(), "dq": d.qvel[self.hg_v].tolist(),
                "tau": d.qfrc_actuator[self.hg_v].tolist(), "quaternion": d.qpos[3:7].tolist(),
                "gyroscope": omega.tolist(), "accelerometer": d.sensor("imu-pelvis-linear-acceleration").data.tolist(),
                "pelvis_xyz_m": d.qpos[:3].tolist(), "velocity_world_m_s": d.qvel[:3].tolist(),
                "yaw_speed_rad_s": float(rotation[2] @ omega)}


def control_socket():
    return socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)


def teleop_connected():
    # The PC2 keyboard program holds this advisory lock throughout its session.
    if os.path.exists(LIVE_LOCK):
        with open(LIVE_LOCK, "r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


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


def handle_request(server, walker, model_path, scene_info):
    try:
        packet, address = server.recvfrom(8192)
    except BlockingIOError:
        return False
    try:
        request = json.loads(packet)
        action = request["action"]
        if request.get("expires_monotonic_ns", sys.maxsize) <= time.monotonic_ns():
            raise ValueError("Expired simulation request")
        if action == "move":
            walker.move(request["velocity"], request.get("duration", PULSE_SECONDS))
            result = walker.status()
        elif action == "set_fsm":
            walker.set_fsm(request["fsm_id"])
            result = walker.status()
        elif action == "set_balance":
            walker.set_balance(request["balance_mode"])
            result = walker.status()
        elif action == "reset":
            walker.reset()
            scene_info["generation"] += 1
            walker.last_capture_ns = None
            result = walker.status()
        elif action == "lowstate":
            result = walker.lowstate()
        elif action == "pose":
            d = walker.data
            result = {"model": str(model_path), "scene_info": scene_info, "generation": scene_info["generation"], "time_s": d.time,
                      "stamp_ns": walker.epoch_ns + round(d.time * 1e9),
                      "qpos": d.qpos.tolist(),
                      "mocap_pos": d.mocap_pos.tolist(), "mocap_quat": d.mocap_quat.tolist()}
        elif action == "capture":
            from sensor_module import LIDAR_RATE_HZ, frame_due, request as sensor_request
            from g1_sensors import capture
            statuses = [sensor_request(sensor, model_path, b"S", scene_info["generation"]) for sensor in ("camera", "lidar")]
            if not all(status.get("fresh") for status in statuses):
                raise RuntimeError("동기 캡처에는 현재 장면에서 측정한 카메라와 LiDAR 프레임이 필요합니다.")
            stamp_ns = walker.epoch_ns + round(walker.data.time * 1e9)
            if not frame_due(stamp_ns, getattr(walker, "last_capture_ns", None), LIDAR_RATE_HZ):
                raise RuntimeError("다음 10 Hz 측정 시각을 기다리세요.")
            meta = dict(scene_info, stamp_ns=stamp_ns)
            result = str(capture(walker.model, walker.data, CAPTURE_DIR, scene_info=meta,
                                 camera_stream=statuses[0]["profile"]["stream"]))
            walker.last_capture_ns = stamp_ns
        elif action == "status":
            from sensor_module import is_running
            result = walker.status()
            result.update(scene_info)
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


def serve(scene, headless, terrain):
    from public_world import PublicWorld
    from sport_process import sport_process
    from viewer_state import ViewerState

    scene_info = {"terrain": terrain, "scene": str(scene.resolve()), "generation": 0}
    with control_socket() as server, tempfile.TemporaryDirectory(prefix="g1-mujoco-model-") as tmp:
        try:
            server.bind(SOCKET)
        except OSError as exc:
            raise RuntimeError("이 컨테이너에서 g1-sim이 이미 실행 중입니다.") from exc
        server.setblocking(False)
        with sport_process(native=True) as sport, closing(PublicWorld(scene)) as walker:
            # Each publisher reads the exact mesh and scene loaded by this running
            # simulator, even when the editable XML changes before its next restart.
            model_path = Path(tmp) / "scene.mjb"
            mujoco.mj_saveModel(walker.model, str(model_path))
            try:
                visual = None if headless else ViewerState(walker.model, walker.data)
                display = nullcontext() if headless else mujoco.viewer.launch_passive(visual.model, visual.data)
                with display as viewer:
                    if viewer is not None:
                        with viewer.lock():
                            viewer.cam.lookat[:] = [0, 0, .75]
                            viewer.cam.distance = 2.6
                            if terrain in ("stairs", "ramp"):
                                viewer.cam.lookat[:] = [1.3, 0, .6]
                                viewer.cam.distance = 4.5
                    print(f"G1 EDU 29 DoF · {terrain} · Unitree g1_ctrl · FixStand에서 대기\n"
                          "보행 시작 · 별도 터미널에서 g1 teleop 후 8 → Enter · f로 FSM 501 확인\n"
                          "센서 대기 · 별도 터미널에서 g1 camera start 또는 g1 lidar start", flush=True)
                    next_tick = next_frame = time.monotonic()
                    while viewer is None or viewer.is_running():
                        if sport.poll() is not None:
                            raise RuntimeError(f"sport DDS service exited with status {sport.returncode}")
                        # Drain simultaneous sensor and operator requests at the same
                        # simulation time while keeping a bounded amount of I/O per step.
                        for _ in range(16):
                            if not handle_request(server, walker, model_path, scene_info):
                                break
                        if walker.command.any() and time.monotonic() >= walker.command_deadline:
                            walker.move([0, 0, 0])
                        walker.step()
                        if viewer is not None and time.monotonic() >= next_frame:
                            with viewer.lock():
                                visual.update(walker.data)
                            viewer.sync()
                            next_frame = time.monotonic() + .02
                        next_tick = max(next_tick + walker.period, time.monotonic())
                        time.sleep(max(0, next_tick - time.monotonic()))
            finally:
                # Wait for the MuJoCo 3.2.3 GLFW render thread before Python exits.
                for thread in threading.enumerate():
                    if getattr(thread, "_target", None) is mujoco.viewer._launch_internal:
                        thread.join()


def main():
    from prepare_g1_edu import TERRAINS, ensure_scene

    parser = argparse.ArgumentParser(prog="g1-sim", description=__doc__)
    parser.add_argument("action", nargs="?", default="serve", choices=("serve", "viewer", "limits", "reset", "capture", "status"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--terrain", choices=TERRAINS, help="실험 장면 선택 (기본값 stairs)")
    source.add_argument("--scene", type=Path, help="편집한 MuJoCo XML 경로")
    parser.add_argument("--headless", action="store_true", help="시뮬레이터를 뷰어 없이 실행")
    args = parser.parse_args()
    if args.headless and args.action != "serve":
        parser.error("--headless는 serve에서 사용하세요.")
    if args.action not in ("serve", "viewer", "limits"):
        if args.scene is not None or args.terrain is not None:
            parser.error("--terrain과 --scene은 serve, viewer, limits에서 사용하세요.")
        result = client(args.action)
        print(result if isinstance(result, str) else json.dumps(result))
        return
    if args.scene is None:
        terrain = args.terrain or "stairs"
        scene = ensure_scene(terrain)
    else:
        terrain = "custom"
        scene = args.scene.expanduser()
    if args.action == "limits":
        from g1_hardware import G1JointLimits
        model = mujoco.MjModel.from_xml_path(str(scene))
        names = [model.joint(j).name for j in model.actuator_trnid[:, 0]]
        limits = G1JointLimits.from_model(model, names)
        print(json.dumps([{"joint": name, "lower_rad": lo, "upper_rad": hi, "max_speed_rad_s": v,
                           "max_torque_nm": tau} for name, lo, hi, v, tau in
                          zip(names, limits.lower, limits.upper, limits.velocity, limits.effort)], indent=2))
        return
    serve(scene, args.headless, terrain)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"g1-sim: {exc}")
