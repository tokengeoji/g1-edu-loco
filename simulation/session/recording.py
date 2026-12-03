# Author: Codex (IIC)
"""Record commands and the simulated pelvis trajectory from the world-owner thread."""

import csv
import hashlib
import json
import math
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from g1stairs.session import run_path


ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "simulation/vendor"
ASSETS = (
    "unitree_rl_gym/deploy/pre_train/g1/motion.pt",
    "unitree_rl_gym/deploy/deploy_mujoco/configs/g1.yaml",
    "unitree_rl_gym/resources/robots/g1_description/scene.xml",
    "unitree_rl_gym/resources/robots/g1_description/g1_12dof.xml",
    "unitree_mujoco/unitree_robots/g1/g1_29dof.xml",
    "hiking_stair/exported/actor.onnx", "hiking_stair/exported/0-depth_encoder.onnx", "hiking_stair/params/env.yaml",
)
SOURCE_FILES = (
    "simulation/session/world.py", "simulation/session/fsm.py", "simulation/session/recording.py",
    "simulation/session/standing.py", "simulation/session/server.py",
    "simulation/teleop/walk.py", "simulation/policy/rollout.py",
    "simulation/mujoco/terrain_scene.py", "simulation/mujoco/terrain_depth.py",
    "src/g1_teleop/control.py",
)
SEGMENT_FIELDS = ("mode", "fsm_id", "controller_backend", "idle_controller", "standing_hold", "braking_to_stand",
                  "pose_constrained", "paused", "pose_epoch", "terrain")
POSITION = ("pelvis_x_m", "pelvis_y_m", "pelvis_z_m")
TARGET = ("target_vx_m_s", "target_vy_m_s", "target_yaw_rad_s")
APPLIED = ("applied_vx_m_s", "applied_vy_m_s", "applied_yaw_rad_s")


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def revision(path):
    path = path.resolve()
    if not (path / ".git").exists():
        return None
    result = subprocess.run(["git", "-c", f"safe.directory={path}", "-C", str(path), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def provenance():
    packages = {}
    for name in ("mujoco", "torch", "onnxruntime", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "packages": packages,
        "project_revision": revision(ROOT), "source_sha256": {f: digest(ROOT / f) for f in SOURCE_FILES},
        "vendor_revisions": {name: revision(VENDOR / name) for name in ("unitree_rl_gym", "unitree_mujoco")},
        "vendor_files_sha256": {f: digest(VENDOR / f) for f in ASSETS},
    }


def clean_json(value):
    """Keep rejected non-standard JSON numbers legible and missing measurements explicit."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def measurement(status):
    row = {field: status.get(field) for field in SEGMENT_FIELDS}
    course = status["course"]
    for name in ("step_count", "riser_height_m", "going_m", "angle_deg"):
        row[name] = course.get(name)
    row.update(sim_time_s=status["sim_time_s"], outcome=status.get("outcome"))
    row.update(zip(POSITION, status["base_position_m"]))
    q = status["base_orientation_wxyz"]
    v = status["base_velocity_world_m_s"]
    omega = status["base_angular_velocity_world_rad_s"]
    row.update(zip(("qw", "qx", "qy", "qz"), q))
    row.update(zip(("world_vx_m_s", "world_vy_m_s", "world_vz_m_s"), v))
    row.update(zip(("world_wx_rad_s", "world_wy_rad_s", "world_wz_rad_s"), omega))
    row.update(zip(TARGET, status["command"]))
    row.update(zip(APPLIED, status["applied_command"]))
    if status.get("waist_dof_count") == 3:
        for field, suffix in (("waist_position_rad", "rad"), ("waist_target_rad", "target_rad")):
            angles = status.get(field) or (None, None, None)
            for axis, angle in zip(("yaw", "roll", "pitch"), angles):
                row[f"waist_{axis}_{suffix}"] = angle
    w, x, y, z = q
    # World coordinates of the pelvis +x axis, from its world quaternion.
    fx, fy, fz = 1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)
    norm = math.hypot(fx, fy)
    row.update(yaw_rad=None, forward_m_s=None, left_m_s=None, yaw_rate_rad_s=None)
    if math.isfinite(norm) and norm > 1e-8:
        row.update(yaw_rad=math.atan2(fy, fx), forward_m_s=(fx*v[0] + fy*v[1]) / norm,
                   left_m_s=(-fy*v[0] + fx*v[1]) / norm)
        # Planar heading derivative from df/dt = omega x f. An upright pelvis has yaw_rate = omega_z.
        row["yaw_rate_rad_s"] = omega[2] - fz * (fx*omega[0] + fy*omega[1]) / (norm*norm)
    return clean_json(row)


def segment(row, course, index):
    return {**{k: row[k] for k in SEGMENT_FIELDS}, "index": index, "course": clean_json(course),
            "first_pose": pose(row), "last_pose": pose(row), "samples": 0, "measured_sim_s": 0.,
            "world_displacement_m": [0., 0., 0.], "measured_forward_m": 0., "measured_left_m": 0.,
            "measured_yaw_rad": 0., "planar_path_m": 0., "integrated_applied_command": [0., 0., 0.],
            "zero_command_sim_s": 0., "zero_command_planar_path_m": 0., "zero_command_yaw_rad": 0.,
            "zero_command_forward_m": 0., "zero_command_left_m": 0.,
            "zero_command_mean_planar_speed_m_s": None, "unmeasurable_intervals": 0}


def pose(row):
    return {k: row[k] for k in ("sim_time_s", *POSITION, "qw", "qx", "qy", "qz", "yaw_rad")}


def accumulate(seg, a, b):
    dt = b["sim_time_s"] - a["sim_time_s"]
    if dt <= 0:
        return
    if any(row[k] is None for row in (a, b) for k in (*POSITION, "yaw_rad")) or any(b[k] is None for k in APPLIED):
        seg["unmeasurable_intervals"] += 1
        return
    delta = [b[k] - a[k] for k in POSITION]
    yaw_delta = math.remainder(b["yaw_rad"] - a["yaw_rad"], 2 * math.pi)
    heading = a["yaw_rad"] + yaw_delta / 2
    c, s = math.cos(heading), math.sin(heading)
    distance = math.hypot(*delta[:2])
    seg["measured_sim_s"] += dt
    for i, k in enumerate(APPLIED):
        seg["world_displacement_m"][i] += delta[i]
        seg["integrated_applied_command"][i] += b[k] * dt
    forward = c * delta[0] + s * delta[1]
    left = -s * delta[0] + c * delta[1]
    seg["measured_forward_m"] += forward
    seg["measured_left_m"] += left
    seg["measured_yaw_rad"] += yaw_delta
    seg["planar_path_m"] += distance
    if b["pose_constrained"] is False and b["paused"] is False and all(b[k] == 0 for k in APPLIED):
        seg["zero_command_sim_s"] += dt
        seg["zero_command_planar_path_m"] += distance
        seg["zero_command_forward_m"] += forward
        seg["zero_command_left_m"] += left
        seg["zero_command_yaw_rad"] += yaw_delta
        seg["zero_command_mean_planar_speed_m_s"] = seg["zero_command_planar_path_m"] / seg["zero_command_sim_s"]


class Recorder:
    """One recorder per simulator owner loop; all methods run sequentially with physics and dispatch."""

    def __init__(self, runs_dir=Path("/workspace/runs")):
        self.runs_dir = Path(runs_dir)
        self.path = None
        self.previous = self.model = None

    @property
    def active(self):
        return self.path is not None

    def engine_metadata(self, world):
        return {"source": "mujoco_surrogate", "inputs": provenance(),
                "physics_timestep_s_at_start": float(world.model.opt.timestep),
                "clock": "wall_monotonic_ns is the server clock. sim_time_s is MuJoCo MjData.time and may reset."}

    def start(self, name, world):
        if self.active:
            raise ValueError(f"Already recording to {self.path}")
        path = run_path(self.runs_dir, name)
        path.mkdir(parents=True, exist_ok=False)
        self.files = ExitStack()
        self.path = path
        try:
            self.metadata = {
                "schema_version": 1, "name": name, "complete": False,
                "opened_utc": utc(), "start_monotonic_ns": time.monotonic_ns(), **self.engine_metadata(world),
                "initial_state": clean_json(world.status()),
                "axes": "Pelvis +X forward, +Y left. Yaw is right-handed about world +Z, in radians.",
                "sampling": "State after each 20 ms controller step and at command boundaries; unchanged paused samples omitted.",
                "command": "target is the live velocity request; applied is the input to the most recent physics interval.",
                "integrated_applied_command": "[forward m, left m, yaw rad], summed over measured time in the commanded body frame.",
                "motion": "Pelvis world position/quaternion and world twist. Signed forward/left travel uses midpoint heading.",
                "drift": "Zero applied vx, vy and yaw, with advancing unconstrained physics. Mean planar speed is path (m) / sim time (s).",
                "segments": "Each mode, controller, hold, constraint, pause or world/pose reset starts a new segment. Samples on opposite sides are never differenced.",
            }
            atomic_json(path / "metadata.json", self.metadata)
            self.trajectory = self.files.enter_context((path / "trajectory.csv").open("x", newline="", encoding="utf-8", buffering=1))
            self.events = self.files.enter_context((path / "events.jsonl").open("x", encoding="utf-8", buffering=1))
            self.writer = None
            self.segments = []
            self.samples = self.event_count = 0
            self.previous = self.model = None
            self.sample(world)
        except BaseException:
            self.files.close()
            self.path = None
            raise
        return {"name": name, "directory": str(path), "active": True}

    def sample(self, world):
        if not self.active:
            return
        status = world.status()
        row = measurement(status)
        now = time.monotonic_ns()
        self.last_seen_ns = now
        if self.model is world.model and row == self.previous:
            return
        prev = self.previous
        new_segment = (self.model is not world.model or prev is None
                       or any(row[k] != prev[k] for k in SEGMENT_FIELDS)
                       or row["sim_time_s"] is None or prev["sim_time_s"] is None
                       or row["sim_time_s"] < prev["sim_time_s"]
                       or (row["sim_time_s"] == prev["sim_time_s"] and pose(row) != pose(prev)))
        if new_segment:
            self.segments.append(segment(row, status["course"], len(self.segments)))
        else:
            accumulate(self.segments[-1], prev, row)
        current = self.segments[-1]
        current["last_pose"] = pose(row)
        current["samples"] += 1
        record = {"sample_index": self.samples, "wall_monotonic_ns": now, "segment": current["index"], **row}
        if self.writer is None:
            self.writer = csv.DictWriter(self.trajectory, fieldnames=record.keys())
            self.writer.writeheader()
        self.writer.writerow(record)
        self.model = world.model
        self.previous = row
        self.samples += 1

    def event(self, request, result, world, error=None, *, received_ns=None):
        if not self.active or not isinstance(request, dict):
            return
        command = request.get("command")
        if error is None and (command in ("status", "health") or
                              (command == "record" and request.get("action") == "status")):
            return
        before = self.samples - 1
        observed = self.last_seen_ns
        self.sample(world)
        event = {"index": self.event_count, "before_sample": before, "after_sample": self.samples - 1,
                 "received_monotonic_ns": received_ns, "before_observed_monotonic_ns": observed,
                 "finished_monotonic_ns": time.monotonic_ns(),
                 "request": request, "result": result, "error": str(error) if error is not None else None,
                 "rpc_ok": error is None}
        self.events.write(json.dumps(clean_json(event), ensure_ascii=False, allow_nan=False) + "\n")
        self.event_count += 1

    def stop(self, world, reason="manual"):
        if not self.active:
            raise ValueError("No active recording")
        try:
            self.sample(world)
            summary = {"name": self.path.name, "directory": str(self.path), "active": False,
                       "source": self.metadata["source"], "reason": reason, "closed_utc": utc(),
                       "elapsed_wall_s": (time.monotonic_ns() - self.metadata["start_monotonic_ns"]) / 1e9,
                       "sample_count": self.samples, "event_count": self.event_count, "segments": self.segments,
                       "in_segment_planar_path_m": sum(s["planar_path_m"] for s in self.segments)}
            atomic_json(self.path / "summary.json", summary)
            atomic_json(self.path / "metadata.json", {**self.metadata, "complete": True, "reason": reason,
                                                      "closed_utc": summary["closed_utc"]})
            return {k: summary[k] for k in ("name", "directory", "active", "reason", "sample_count", "event_count",
                                            "elapsed_wall_s", "in_segment_planar_path_m")}
        finally:
            self.files.close()
            self.model = self.previous = self.path = None
