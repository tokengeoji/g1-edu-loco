# Author: Codex (IIC)
"""Run the released 29-joint stair policy against a moving virtual G1 head camera."""
import argparse
from collections import deque
from contextlib import closing, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from xml.etree import ElementTree

import mujoco
import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image

if __package__:
    from .prepare import DEFAULT_MODEL, FILES, HERE, verify
else:
    from prepare import DEFAULT_MODEL, FILES, HERE, verify

sys.path.insert(0, str(HERE.parent / "mujoco"))
sys.path.insert(0, str(HERE.parents[1]))
from terrain_scene import POLICY_TERRAINS, add_terrain, add_terrain_arguments, continuous_height_at, descent_height_at, terrain_options
from simulation.mujoco.g1_hardware import G1JointLimits, G1LimitAudit, G1StepCheckpoint, URDF_RELATIVE, URDF_SHA256
from simulation.monitoring.sim_state import SimStateRecorder
from simulation.policy.stair_depth import HeadDepth

DEFAULT_XML = HERE.parent / "vendor/unitree_mujoco/unitree_robots/g1/g1_29dof.xml"
# Inference joint order from project-instinct/instinct_onboard, G1_29Dof_TorsoBase.
# The torso-root training model defines all three waist joints with reversed signs.
JOINTS = [s + "_joint" for s in (
    "left_shoulder_pitch", "right_shoulder_pitch", "waist_pitch", "left_shoulder_roll", "right_shoulder_roll",
    "waist_roll", "left_shoulder_yaw", "right_shoulder_yaw", "waist_yaw", "left_elbow", "right_elbow",
    "left_hip_pitch", "right_hip_pitch", "left_wrist_roll", "right_wrist_roll", "left_hip_roll", "right_hip_roll",
    "left_wrist_pitch", "right_wrist_pitch", "left_hip_yaw", "right_hip_yaw", "left_wrist_yaw", "right_wrist_yaw",
    "left_knee", "right_knee", "left_ankle_pitch", "right_ankle_pitch", "left_ankle_roll", "right_ankle_roll")]
SIGNS = np.array([-1 if s.startswith("waist_") else 1 for s in JOINTS])
OBS_NAMES = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions")
DEPTH_HISTORY_INDICES = range(-36, 0, 5)  # Eight observations, oldest first.


class ConfigLoader(yaml.SafeLoader):
    """The release uses sequence tags for tuples and slice metadata."""


for tag in ("python/tuple", "python/object/apply:builtins.slice"):
    ConfigLoader.add_constructor("tag:yaml.org,2002:" + tag, ConfigLoader.construct_sequence)


def resolve(config, name, default=None):
    if isinstance(config, (float, int)):
        return config
    for pattern, value in config.items():
        if re.fullmatch(pattern, name):
            return value
    if default is None:
        raise ValueError(f"Missing model setting for {name}")
    return default


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _shape_matches(actual, expected):
    if actual is None or len(actual) != len(expected):
        return False
    batch = actual[0]
    if batch is not None and not isinstance(batch, str) and batch != expected[0]:
        return False
    for got, want in zip(actual[1:], expected[1:]):
        if got != want:
            return False
    return True


def _resolve_unique(base, rel_candidates, kind):
    found = []
    for rel in rel_candidates:
        candidate = base / rel
        if candidate.is_file():
            found.append(candidate)
    if not found:
        searched = ", ".join(str(base / rel) for rel in rel_candidates)
        raise FileNotFoundError(f"Missing {kind} ONNX in {base} (searched: {searched})")
    # Prefer exported/ layout if present; disallow ambiguous different files in the same directory.
    first_dir = found[0].parent
    same_dir = [p for p in found if p.parent == first_dir]
    if len(same_dir) > 1:
        hashes = {_sha256_file(p) for p in same_dir}
        if len(hashes) > 1:
            names = ", ".join(p.name for p in same_dir)
            raise ValueError(f"Ambiguous {kind} ONNX files in {first_dir}: {names}")
    return same_dir[0]


def resolve_model_files(path, config_path=None):
    base = Path(path)
    if not base.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {base}")
    encoder_path = _resolve_unique(
        base,
        ("exported/0-depth_encoder.onnx", "exported/encoder.onnx", "0-depth_encoder.onnx", "encoder.onnx"),
        "encoder",
    )
    actor_path = _resolve_unique(base, ("exported/actor.onnx", "actor.onnx"), "actor")

    env_candidates = [base / "params/env.yaml", base / "env.yaml"]
    if config_path is not None:
        cp = Path(config_path)
        env_candidates.append(cp if cp.is_file() else cp / "params/env.yaml")
    env_candidates.extend([
        Path("/workspace/simulation/vendor/hiking_stair/params/env.yaml"),
        DEFAULT_MODEL / "params/env.yaml",
    ])
    env_path = next((p for p in env_candidates if p.is_file()), None)
    if env_path is None:
        raise FileNotFoundError(f"Missing params/env.yaml for model {base}")
    return encoder_path, actor_path, env_path


def verify_onnx_io(encoder, actor):
    enc_ins, enc_outs = encoder.get_inputs(), encoder.get_outputs()
    act_ins, act_outs = actor.get_inputs(), actor.get_outputs()
    if len(enc_ins) != 1 or len(enc_outs) != 1:
        raise ValueError(f"Encoder ONNX must have 1 input and 1 output, got {len(enc_ins)} in / {len(enc_outs)} out")
    if len(act_ins) != 1 or len(act_outs) != 1:
        raise ValueError(f"Actor ONNX must have 1 input and 1 output, got {len(act_ins)} in / {len(act_outs)} out")
    checks = [
        ("encoder.input", enc_ins[0], (1, 8, 18, 32)),
        ("encoder.output", enc_outs[0], (1, 128)),
        ("actor.input", act_ins[0], (1, 896)),
        ("actor.output", act_outs[0], (1, 29)),
    ]
    io_spec = {}
    for label, tensor, expected_shape in checks:
        shape = list(tensor.shape)
        ttype = str(tensor.type)
        if ttype != "tensor(float)":
            raise ValueError(f"ONNX {label} type mismatch: expected tensor(float), got {ttype}")
        if not _shape_matches(shape, expected_shape):
            raise ValueError(f"ONNX {label} shape mismatch: expected {list(expected_shape)}, got {shape}")
        io_spec[label] = {"name": tensor.name, "shape": shape, "expected_shape": list(expected_shape), "type": ttype}
    return io_spec


def _urdf_effort_limits(joint_names, urdf_path=None):
    if urdf_path is None:
        installed = Path("/opt/unitree_rl_gym") / URDF_RELATIVE
        vendored = HERE.parent / "vendor/unitree_rl_gym" / URDF_RELATIVE
        urdf_path = installed if installed.is_file() else vendored
    source = Path(urdf_path).read_bytes()
    if hashlib.sha256(source).hexdigest() != URDF_SHA256:
        raise ValueError("URDF effort limits require the pinned Unitree 29-axis URDF")
    joints = {j.get("name"): j for j in ElementTree.fromstring(source).findall("joint[@type='revolute']")}
    return np.array([float(joints[name].find("limit").attrib["effort"]) for name in joint_names], dtype=float)


def _iter_world_geoms(spec):
    if hasattr(spec.worldbody, "geoms"):
        return list(spec.worldbody.geoms)
    geoms = []
    geom = spec.worldbody.first_geom()
    while geom is not None:
        geoms.append(geom)
        geom = spec.worldbody.next_geom(geom)
    return geoms


class StairPolicy:
    def __init__(self, path, *, config_path=None, verify_public_sha256=False):
        path = Path(path)
        if verify_public_sha256:
            for filename, digest in FILES.items():
                verify((path / filename).read_bytes(), digest)
        encoder_path, actor_path, env_path = resolve_model_files(path, config_path=config_path)
        encoder_sha = _sha256_file(encoder_path)
        actor_sha = _sha256_file(actor_path)
        env_sha = _sha256_file(env_path)
        if env_path.parent.parent != path and env_sha != FILES["params/env.yaml"]:
            raise ValueError(f"Fallback env.yaml SHA-256 mismatch: {env_path}")
        export_json_path = path / "export.json"
        export_meta = None
        if export_json_path.is_file():
            export_meta = json.loads(export_json_path.read_text())
            listed = export_meta.get("files") or {}
            for loaded_path, actual_sha in ((encoder_path, encoder_sha), (actor_path, actor_sha)):
                if loaded_path.name in listed and listed[loaded_path.name] != actual_sha:
                    raise ValueError(
                        f"SHA-256 mismatch against export.json for {loaded_path.name}: "
                        f"expected {listed[loaded_path.name]}, got {actual_sha}"
                    )
        self.cfg = yaml.load(env_path.read_text(), Loader=ConfigLoader)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(str(encoder_path), options, providers=["CPUExecutionProvider"])
        self.actor = ort.InferenceSession(str(actor_path), options, providers=["CPUExecutionProvider"])
        io_spec = verify_onnx_io(self.encoder, self.actor)
        is_public = (
            encoder_sha == FILES["exported/0-depth_encoder.onnx"]
            and actor_sha == FILES["exported/actor.onnx"]
            and env_sha == FILES["params/env.yaml"]
        )
        self.model_info = {
            "model_dir": str(path.resolve()),
            "encoder_path": str(encoder_path.resolve()),
            "actor_path": str(actor_path.resolve()),
            "env_yaml_path": str(env_path.resolve()),
            "encoder_sha256": encoder_sha,
            "actor_sha256": actor_sha,
            "env_yaml_sha256": env_sha,
            "files_sha256": {
                encoder_path.name: encoder_sha,
                actor_path.name: actor_sha,
                "params/env.yaml": env_sha,
            },
            "io": io_spec,
            "io_verified": True,
            "is_public_release_sha256": is_public,
            "export_json": export_meta,
        }
        self.prev = np.zeros(29, np.float32)
        self.histories = {}
        self.depth_history = deque(maxlen=37)
        self.delay_ticks = 0
        self.last_encoder_input = None
        self.last_frame_times_s = None
        terms = self.cfg["observations"]["policy"]
        self.scales = [terms[key]["scale"] or 1 for key in OBS_NAMES]
        for name in OBS_NAMES:
            self.histories[name] = deque(maxlen=terms[name]["history_length"])

    def depth_frames(self):
        return np.stack([self.depth_history[i - self.delay_ticks][1] for i in DEPTH_HISTORY_INDICES])

    def action(self, angular, gravity, cmd, q_rel, dq, depth, sample_time_s):
        sample = (sample_time_s, depth)
        if not self.depth_history:
            self.depth_history.extend([sample] * self.depth_history.maxlen)
        else:
            self.depth_history.append(sample)
        # Eight frames, oldest to newest, spaced by 5 policy ticks. Zero optional frame delay.
        frames = self.depth_frames()[None]
        latent = self.encoder.run(None, {self.encoder.get_inputs()[0].name: frames})[0]
        terms = []
        for name, scale, obs in zip(OBS_NAMES, self.scales, (angular, gravity, cmd, q_rel, dq, self.prev)):
            history = self.histories[name]
            obs = np.asarray(obs, dtype=np.float32) * scale
            if not history:
                history.extend([obs] * history.maxlen)
            else:
                history.append(obs)
            terms.append(np.stack(history).ravel())
        actor_input = np.concatenate([*terms, latent.ravel()])[None]
        self.prev = self.actor.run(None, {self.actor.get_inputs()[0].name: actor_input})[0][0]
        if not np.isfinite(self.prev).all():
            raise ValueError("Non-finite policy action")
        self.last_actor_input = actor_input
        self.last_encoder_input = frames
        self.last_frame_times_s = np.array([self.depth_history[i - self.delay_ticks][0] for i in DEPTH_HISTORY_INDICES])
        return self.prev


class VirtualG1:
    def __init__(self, xml, terrain, cfg, terrain_settings, configure_scene=None, initial_y_m=0., initial_knee_offset_rad=0.,
                 *, initial_yaw_deg=0., terrain_friction=None, depth_delay_exposures=0, landing_hold_s=0.,
                 urdf_path=None, reference_xml=None):
        # MuJoCo 3.2.3 loads into the instance. Newer bindings return a new spec.
        spec = mujoco.MjSpec()
        loaded = spec.from_file(str(Path(xml).resolve()))
        if loaded is not None:
            spec = loaded
        self.truth = add_terrain(spec, terrain, **terrain_settings)
        directional = ({"type": mujoco.mjtLightType.mjLIGHT_DIRECTIONAL}
                       if hasattr(mujoco, "mjtLightType") else {"directional": True})
        spec.worldbody.add_light(name="iic_course_light", **directional,
                                 pos=[0, -2, 4], dir=[0.3, 0.4, -1], diffuse=[0.85, 0.85, 0.85])
        if terrain_friction is not None:
            mu = float(terrain_friction)
            if not math.isfinite(mu) or mu <= 0:
                raise ValueError(f"terrain_friction must be finite and positive, got {terrain_friction!r}")
            if abs(mu - 1.0) > 1e-12:
                # Robot foot spheres have default friction=1.0 and priority=0.
                # Setting world terrain geoms to priority=1 ensures effective MuJoCo contact friction equals mu
                # without touching any robot link/geom property verified by verify_robot_model().
                for geom in _iter_world_geoms(spec):
                    geom.friction = [mu, 0.005, 0.0001]
                    geom.priority = 1
        if configure_scene is not None:
            configure_scene(spec)
        self.model = model = spec.compile()
        model.vis.headlight.ambient[:] = 0.4
        self.data = data = mujoco.MjData(model)
        model.opt.timestep = 0.002
        self.torso = model.body("torso_link").id
        self.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        joints = np.array([model.joint(name).id for name in JOINTS])
        self.qidx = model.jnt_qposadr[joints]
        self.vidx = model.jnt_dofadr[joints]
        self.motor = np.array([np.flatnonzero(model.actuator_trnid[:, 0] == joint).item() for joint in joints])
        robot = cfg["scene"]["robot"]
        gains = [next(group for group in robot["actuators"].values() if any(re.fullmatch(p, name)
                      for p in group["joint_names_expr"])) for name in JOINTS]
        def setting(key):
            return np.array([resolve(group[key], name) for group, name in zip(gains, JOINTS)])
        self.kp, self.kd = setting("stiffness"), setting("damping")
        self.urdf_effort_limits = _urdf_effort_limits(JOINTS, urdf_path)
        limits = G1JointLimits.from_model(model, JOINTS, urdf_path, reference_xml=reference_xml)
        self.limits = replace(limits, velocity=np.minimum(limits.velocity, setting("velocity_limit_sim")),
                              effort=np.minimum(limits.effort, setting("effort_limit_sim")))
        self.audit = G1LimitAudit(JOINTS)
        self.command_clips = {"position_joint_updates": 0, "target_rate_joint_updates": 0,
                              "torque_joint_substeps": 0}
        self.ctrl_lower, self.ctrl_upper = model.actuator_ctrlrange[self.motor].T
        self.default = np.array([resolve(robot["init_state"]["joint_pos"], name, 0.) for name in JOINTS])
        self.action_scale = np.array([resolve(cfg["actions"]["joint_pos"]["scale"], name) for name in JOINTS])
        data.qpos[self.qidx] = self.default * SIGNS
        data.qpos[1] += initial_y_m
        if initial_yaw_deg:
            yaw_rad = math.radians(float(initial_yaw_deg))
            q_yaw = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)])
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, q_yaw, data.qpos[3:7])
            data.qpos[3:7] = rotated
        for name in ("left_knee_joint", "right_knee_joint"):
            data.qpos[self.qidx[JOINTS.index(name)]] += initial_knee_offset_rad
        mujoco.mj_forward(model, data)
        # Set the training torso spawn height on the pelvis-root MJCF.
        data.qpos[2] += robot["init_state"]["pos"][2] - data.xpos[self.torso, 2]
        if terrain == "stairs_down":
            data.qpos[2] += self.truth["upper_z_m"]
        mujoco.mj_forward(model, data)
        self.previous_target = data.qpos[self.qidx].copy()
        initial_ok = self.audit.observe(self.limits, self.previous_target, data.qvel[self.vidx],
                                        data.qfrc_actuator[self.vidx])
        if not initial_ok:
            raise ValueError(f"Initial joint state exceeds the G1 limits: {self.audit.report()}")
        self.limit_stop_time = None
        self.checkpoint = G1StepCheckpoint(model)
        self.ascent = self.descent = self.continuous = self.strict_hold = None
        if terrain == "stairs":
            from simulation.policy.descent import AscentProgress
            self.ascent = AscentProgress(model, self.truth, self.feet)
        elif terrain == "stairs_down":
            from simulation.policy.descent import DescentProgress
            self.descent = DescentProgress(model, self.truth, self.feet)
        elif terrain == "stairs_up_down":
            from simulation.policy.descent import ContinuousProgress
            self.continuous = ContinuousProgress(model, self.truth, self.feet, self.torso)
        if terrain != "flat" and landing_hold_s > 0:
            from simulation.policy.descent import StrictLandingHold
            self.strict_hold = StrictLandingHold(model, self.truth, self.feet, self.torso, hold_s=landing_hold_s)
        self.camera = HeadDepth(cfg["scene"]["camera"], delay_exposures=depth_delay_exposures)
        self.recent_raw = deque(maxlen=2)

    def observe(self, policy, cmd):
        model, data = self.model, self.data
        angular_linear = np.empty(6)
        # The policy observes angular velocity in torso-link axes, like projected gravity.
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, self.torso, angular_linear, 1)
        gravity = -data.xmat[self.torso].reshape(3, 3)[2]
        depth = self.camera.capture(model, data, self.torso)
        body = (angular_linear[:3], gravity, cmd, data.qpos[self.qidx] * SIGNS - self.default,
                data.qvel[self.vidx] * SIGNS)
        previous = policy.prev
        action = policy.action(*body, depth, self.camera.delivered_time_s)
        if getattr(policy, "delay_ticks", 0) == 1:
            self.recent_raw.append((self.camera.delivered_time_s, self.camera.delivered_raw, depth))
            t, raw, depth = self.recent_raw[0]
            self.camera.last_axial_m = raw
        if getattr(self, "trace", None) is not None:
            self.trace.inference((*body, previous), float(data.time), policy)
            self.trace_command = cmd
        return (self.default + self.action_scale * action) * SIGNS, depth

    def step(self, target, *, before_substep=None, after_accepted_substep=None):
        if self.limit_stop_time is not None:
            return False
        model, data = self.model, self.data
        period = 0.02
        position_target = np.clip(target, self.limits.lower, self.limits.upper)
        applied_target = self.limits.limit_position_commands(target, self.previous_target, period)
        self.command_clips["position_joint_updates"] += int(np.count_nonzero(np.abs(target - position_target) > 1e-10))
        self.command_clips["target_rate_joint_updates"] += int(np.count_nonzero(np.abs(position_target - applied_target) > 1e-10))
        trace = getattr(self, "trace", None)
        if trace is not None:
            inference_id = len(trace.policy_rows["inference_id"]) - 1
            trace.command(target, position_target, applied_target, self.previous_target,
                          self.trace_command, float(data.time), inference_id)
        self.previous_target = applied_target
        for _ in range(round(period / model.opt.timestep)):
            velocity = data.qvel[self.vidx]
            effort = self.kp * (applied_target - data.qpos[self.qidx]) - self.kd * velocity
            applied_effort = np.clip(self.limits.limit_effort(effort, velocity), self.ctrl_lower, self.ctrl_upper)
            self.command_clips["torque_joint_substeps"] += int(np.count_nonzero(np.abs(effort - applied_effort) > 1e-10))
            if trace is not None:
                trace.physics.begin(self)
            if before_substep is not None:
                before_substep()
            self.checkpoint.save(data)
            data.ctrl[self.motor] = applied_effort
            mujoco.mj_step(model, data)
            accepted = self.audit.observe(self.limits, data.qpos[self.qidx], data.qvel[self.vidx],
                                          data.qfrc_actuator[self.vidx])
            try:
                if trace is not None:
                    trace.physics.finish(self, effort, applied_effort, accepted, inference_id)
            finally:
                if not accepted:
                    self.limit_stop_time = float(data.time)
                    self.checkpoint.restore(data)
            if not accepted:
                return False
            if after_accepted_substep is not None and after_accepted_substep():
                break
            floor_hit = False
            if getattr(self, "ascent", None) is not None:
                self.ascent.observe(model, data)
                if self.ascent.floor_contact_s is not None:
                    floor_hit = True
            if getattr(self, "descent", None) is not None:
                self.descent.observe(model, data)
                if self.descent.floor_contact_s is not None:
                    floor_hit = True
            if getattr(self, "continuous", None) is not None:
                self.continuous.observe(model, data)
                if self.continuous.floor_contact_s is not None:
                    floor_hit = True
            if getattr(self, "strict_hold", None) is not None:
                self.strict_hold.observe(model, data, floor_contact=floor_hit)
            if floor_hit:
                break
            if getattr(self, "strict_hold", None) is not None:
                if self.strict_hold.completed and (self.continuous is None or self.continuous.stabilized):
                    break
            elif getattr(self, "continuous", None) is not None and self.continuous.stabilized:
                break
            if self.camera.exposure_due(float(data.time)):
                # mj_step leaves link transforms at the pre-integration pose.
                mujoco.mj_fwdPosition(model, data)
                self.camera.update(model, data, self.torso)
        mujoco.mj_forward(model, data)
        return True

    def landing_feet(self):
        if self.truth["terrain"] == "flat":
            return set()
        landing = self.model.geom("iic_landing").id
        contacts = set()
        for contact in self.data.contact:
            if landing in contact.geom and contact.dist <= 0:
                other = contact.geom[1] if landing == contact.geom[0] else contact.geom[0]
                body = self.model.geom_bodyid[other]
                normal_z = contact.frame[2] if landing == contact.geom[0] else -contact.frame[2]
                if body in self.feet and (self.descent is None and self.continuous is None or normal_z >= .95):
                    contacts.add(self.feet.index(body))
        return contacts


def tread_contacts(robot, tread_ids):
    """Return (step number, foot) for contacts on an upward-facing tread."""
    hits = []
    for contact in robot.data.contact:
        if contact.dist > 0:
            continue
        g0, g1 = contact.geom
        if g0 in tread_ids:
            tread, other, normal_z = g0, g1, contact.frame[2]
        elif g1 in tread_ids:
            tread, other, normal_z = g1, g0, -contact.frame[2]
        else:
            continue
        body = robot.model.geom_bodyid[other]
        if normal_z >= 0.95 and body in robot.feet:
            hits.append((tread_ids[tread], ("left", "right")[robot.feet.index(body)]))
    return hits


def save_depth(output, name, policy, sample_time, torso_xyz, speed, raw_axial_m):
    frames = policy.last_encoder_input[0]
    np.savez_compressed(output / f"depth_{name}.npz", frames=frames, sim_time_s=sample_time,
                        torso_xyz_m=torso_xyz, cmd_vx_m_s=speed, frame_times_s=policy.last_frame_times_s,
                        latest_raw_axial_m=raw_axial_m, latest_exposure_s=policy.last_frame_times_s[-1],
                        frame_offsets_s=policy.last_frame_times_s - sample_time)
    gray = (255 * frames).round().astype(np.uint8)
    montage = np.concatenate([np.concatenate(row, axis=1) for row in (gray[:4], gray[4:])], axis=0)
    resample = getattr(Image, "Resampling", Image).NEAREST
    Image.fromarray(montage).resize((512, 144), resample).save(output / f"depth_{name}.png")


def run(args, trace, policy=None):
    opened_utc = datetime.now(timezone.utc).isoformat()
    if policy is None:
        policy = StairPolicy(args.checkpoint)
    hold_s = getattr(args, "landing_hold_s", 0.)
    robot = VirtualG1(args.xml, args.terrain, policy.cfg, args.terrain_settings,
                      initial_y_m=getattr(args, "initial_y_m", 0.),
                      initial_yaw_deg=getattr(args, "initial_yaw_deg", 0.),
                      initial_knee_offset_rad=getattr(args, "initial_knee_offset_rad", 0.),
                      terrain_friction=getattr(args, "terrain_friction", None),
                      depth_delay_exposures=getattr(args, "depth_delay_exposures", 0),
                      landing_hold_s=hold_s)
    policy.delay_ticks = getattr(args, "depth_delay_ticks", 0)
    if getattr(args, "full_trace", False):
        from simulation.policy.episode_trace import EpisodeTrace
        robot.trace = EpisodeTrace(args, robot, policy, JOINTS, SIGNS, opened_utc)
        robot.camera.on_frame = robot.trace.frame
    if robot.continuous is not None:
        if hold_s < 1. or not math.isfinite(hold_s):
            raise ValueError("The continuous course requires at least 1 second of lower landing hold")
        robot.continuous.required_stop_steps = math.ceil(hold_s / robot.model.opt.timestep)
    landing_time = None
    settled_s = 0.
    data = robot.data
    if args.viewer:
        from interactive_view import PolicyView
        window = PolicyView(robot, args.show_depth)
    else:
        window = nullcontext()
    result = "time_limit"
    last_contact = [-math.inf, -math.inf]
    tread_ids = {robot.model.geom(f"iic_tread_{n}").id: n
                 for n in range(1, robot.truth.get("step_count", 0) + 1)}
    first_touches = {}
    stable_time = 0.
    start_x = float(data.xpos[robot.torso, 0])
    max_x = start_x
    approach_saved = False
    last_sample = None
    recording = closing(SimStateRecorder(robot.model, args.output)) if args.output else nullcontext()
    with recording as recorder, window as view:
        if recorder:
            recorder.sample(data)
        for tick in range(math.ceil(args.seconds / 0.02)):
            if view and not view.wait_for_step():
                result = "viewer_closed" if tick else "cancelled_before_start"
                break
            start = time.monotonic()
            sample_time = float(data.time)
            speed = args.speed if tick * 0.02 >= 1.0 and landing_time is None else 0.0
            target, depth = robot.observe(policy, np.array([speed, 0, 0]))
            if args.output:
                last_sample = (float(data.time), data.xpos[robot.torso].copy(), speed, robot.camera.last_axial_m)
                approach_x = robot.truth.get("start_x_m", .85) - .20
                if not approach_saved and last_sample[1][0] >= approach_x:
                    save_depth(args.output, "approach", policy, *last_sample)
                    approach_saved = True
            if robot.continuous is not None:
                robot.continuous.stop_commanded = landing_time is not None and speed == 0.
            if robot.strict_hold is not None:
                robot.strict_hold.stop_commanded = landing_time is not None and speed == 0.
            within_limits = robot.step(target)
            x, y, z = map(float, data.xpos[robot.torso])
            max_x = max(max_x, x)
            upright = float(data.xmat[robot.torso].reshape(3, 3)[2, 2])
            for side in robot.landing_feet():
                last_contact[side] = data.time
            if tread_ids:
                for number, foot in tread_contacts(robot, tread_ids):
                    first_touches.setdefault(number, {}).setdefault(foot, round(float(data.time), 3))
            if trace and data.time > sample_time:
                trace.writerow((f"{data.time:.3f}", x, y, z, upright, speed, float(depth.min()),
                                float(depth.max()), *[t == data.time for t in last_contact],
                                f"{policy.last_frame_times_s[-1]:.3f}",
                                f"{sample_time - policy.last_frame_times_s[-1]:.3f}",
                                np.isfinite(robot.camera.last_axial_m).sum()))
            if view:
                view.show_sample(depth, robot.camera.last_inference_time_s)
            if not within_limits:
                result = "hardware_limit_exceeded"
                if recorder:
                    recorder.sample(data, force=True)
                break
            support_z = 0.
            if robot.ascent is not None and robot.ascent.floor_contact_s is not None:
                result = "course_exit"
                break
            if robot.descent is not None:
                if robot.descent.floor_contact_s is not None:
                    result = "course_exit"
                    break
                support_z = descent_height_at(robot.truth, x, y)
            if robot.continuous is not None:
                if robot.continuous.floor_contact_s is not None:
                    result = "course_exit"
                    break
                support_z = continuous_height_at(robot.truth, x, y)
            if not np.isfinite(data.qpos).all() or z < support_z + .40 or upright < .50:
                result = "fall"
                break
            if recorder:
                recorder.sample(data)
            truth = robot.truth
            if args.terrain != "flat":
                on_top = (truth["finish_x_m"] <= x <= truth["landing_end_x_m"] and
                          abs(y) < truth["width_m"] / 2 and upright > .8 and
                          z > truth["landing_z_m"] + .5 and data.time - min(last_contact) < .5)
                stable_time = stable_time + .02 if on_top else 0.
                if stable_time >= .25 and landing_time is None:
                    landing_time = float(data.time)
                    if hold_s == 0.:
                        result = "landing_reached"
                        break
                if robot.strict_hold is not None:
                    if robot.strict_hold.completed and (robot.continuous is None or robot.continuous.stabilized):
                        result = robot.continuous.destination_outcome() if robot.continuous is not None else "landing_stabilized"
                        break
                elif robot.continuous is not None:
                    if robot.continuous.stabilized:
                        result = robot.continuous.destination_outcome()
                        break
                elif landing_time is not None and data.time > landing_time:
                    twist = np.empty(6)
                    mujoco.mj_objectVelocity(robot.model, data, mujoco.mjtObj.mjOBJ_XBODY, robot.torso, twist, 0)
                    stopped = on_top and len(robot.landing_feet()) == 2 and np.linalg.norm(twist[3:5]) <= .10
                    settled_s = settled_s + .02 if stopped else 0.
                    if settled_s + 1e-12 >= hold_s:
                        result = "landing_stabilized"
                        break
            if view:
                time.sleep(max(0, .02 - (time.monotonic() - start)))
        if view and result not in ("viewer_closed", "cancelled_before_start"):
            view.hold_result(result)
    if last_sample is not None:
        save_depth(args.output, "last8", policy, *last_sample)
    if robot.ascent is not None and result in ("landing_reached", "landing_stabilized"):
        if robot.ascent.ordered_levels < robot.truth["step_count"]:
            result = "incomplete_ascent"
    if robot.descent is not None and result in ("landing_reached", "landing_stabilized"):
        if robot.descent.ordered_levels < robot.truth["step_count"]:
            result = "incomplete_descent"
    limits_report = robot.audit.report()
    limits_report["command_clips"] = robot.command_clips
    limits_report["rejected_substep_time_s"] = robot.limit_stop_time
    limits_report["last_accepted_sim_time_s"] = float(data.time)
    report = {"outcome": result, "terrain": args.terrain,
            "hardware_qualified_landing": result in ("landing_reached", "landing_stabilized") and limits_report["state_within_limits"],
            "hardware_limits": limits_report, "policy_depth_sensor": robot.camera.report(),
            "model_info": getattr(policy, "model_info", None),
            "session_opened_utc": opened_utc, "mujoco_version": mujoco.__version__,
            "onnxruntime_version": ort.__version__,
            "speed_m_s": args.speed, "sim_time_s": round(data.time, 3),
            "max_progress_x_m": round(max_x - start_x, 3), "last_torso_xyz_m": data.xpos[robot.torso].tolist(),
            "left_right_landing_contacts_seen": [math.isfinite(t) for t in last_contact],
            "first_tread_top_contact_s": dict(sorted(first_touches.items())), "course": robot.truth}
    if robot.ascent is not None:
        report.update(ascent_ordered_levels=robot.ascent.ordered_levels,
                      ascent_support_threshold_n=robot.ascent.threshold_n,
                      ascent_support_min_steps=robot.ascent.min_steps,
                      ascent_floor_contact_pre_s=robot.ascent.floor_contact_s)
    if robot.descent is not None:
        report.update(descent_ordered_levels=robot.descent.ordered_levels,
                      descent_support_threshold_n=robot.descent.threshold_n,
                      descent_support_min_steps=robot.descent.min_steps,
                      descent_floor_contact_pre_s=robot.descent.floor_contact_s)
    if robot.strict_hold is not None:
        report["strict_landing_hold"] = robot.strict_hold.report()
        settled_s = robot.strict_hold.consecutive * robot.model.opt.timestep
    if robot.continuous is not None:
        report["continuous_course"] = robot.continuous.report()
        settled_s = robot.continuous.stopped_steps * robot.model.opt.timestep
    if hold_s or robot.descent is not None or robot.ascent is not None:
        report.update(landing_first_reached_s=landing_time, continuous_stopped_s=settled_s,
                      landing_hold_required_s=hold_s)
    if getattr(robot, "trace", None) is not None:
        report["trace_status"] = robot.trace.finish(report)
        if report["trace_status"] == "INVALID":
            report.update(simulated_outcome=result, outcome="invalid", hardware_qualified_landing=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", choices=POLICY_TERRAINS, default="stairs")
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--speed", type=float, default=.5, help="forward command in m/s after first simulated second")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, help="new run directory for trajectory.csv and result.json")
    parser.add_argument("--full-trace", action="store_true", help="record every exposure, inference and candidate step")
    parser.add_argument("--source-commit", help="source revision for archived runs")
    parser.add_argument("--seed", type=int, help="ID of the seeded initial condition supplied by the matrix")
    parser.add_argument("--initial-y-m", type=float, default=0., help="lateral spawn offset, within ±0.10 m")
    parser.add_argument("--initial-knee-offset-rad", type=float, default=0., help="paired knee reset sensitivity")
    parser.add_argument("--depth-delay-ticks", type=int, choices=(0, 1), default=0)
    parser.add_argument("--landing-hold-s", type=float, help="hold a zero command on the destination landing for this many seconds")
    parser.add_argument("--viewer", action="store_true", help="open paused MuJoCo window; Space play/pause, N step, Q close")
    parser.add_argument("--show-depth", action="store_true", help="show the most recent 32x18 policy input in the viewer")
    add_terrain_arguments(parser)
    args = parser.parse_args()
    try:
        args.terrain_settings = terrain_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.landing_hold_s is None:
        args.landing_hold_s = 1. if args.terrain == "stairs_up_down" else 0.
    if args.terrain == "stairs_up_down" and args.landing_hold_s < 1.:
        parser.error("--terrain stairs_up_down requires at least one second of lower landing hold")
    if args.full_trace and not args.output:
        parser.error("--full-trace requires --output")
    if not (abs(args.initial_y_m) <= .10 and abs(args.initial_knee_offset_rad) <= .15
            and math.isfinite(args.landing_hold_s) and args.landing_hold_s >= 0):
        parser.error("initial pose or landing hold outside the diagnostic range")
    if args.show_depth and not args.viewer:
        parser.error("--show-depth requires --viewer")
    if not (math.isfinite(args.seconds) and args.seconds > 0 and math.isfinite(args.speed) and args.speed >= 0):
        parser.error("expected positive finite duration and nonnegative finite speed")
    if not args.xml.is_file() or not (args.checkpoint / "exported/actor.onnx").is_file():
        parser.error("Model missing. Run the simulation setup and simulation/policy/prepare.py first.")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        print(f"Recording: {args.output.resolve()}", file=sys.stderr, flush=True)
    with ((args.output / "trajectory.csv").open("x", newline="") if args.output else nullcontext()) as file:
        trace = csv.writer(file) if file else None
        if trace:
            trace.writerow(("sim_time_s", "torso_x_m", "torso_y_m", "torso_z_m", "torso_up_z", "cmd_vx_m_s",
                            "depth_norm_min", "depth_norm_max", "left_landing_contact", "right_landing_contact",
                            "depth_exposure_s", "depth_age_at_inference_s", "depth_valid_pixels"))
        try:
            result = run(args, trace)
        except Exception as exc:
            if args.full_trace:
                (args.output / "result.json").write_text(json.dumps(dict(outcome="invalid", trace_status="INVALID",
                    error_type=type(exc).__name__, reason=str(exc), run_id=args.output.name)) + "\n")
            raise
    report = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        (args.output / "result.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
