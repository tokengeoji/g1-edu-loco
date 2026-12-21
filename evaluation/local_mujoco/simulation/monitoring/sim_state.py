# Author: Codex (IIC)
"""Record MuJoCo joint dynamics for the existing G1 monitoring dashboard."""

import json
from pathlib import Path

import mujoco


def actuator_joints(model):
    joints = []
    for actuator in range(model.nu):
        joint = int(model.actuator_trnid[actuator, 0])
        if (model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
                or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Expected a motor attached to a hinge joint")
        joints.append((model.joint(joint).name, int(model.jnt_qposadr[joint]),
                            int(model.jnt_dofadr[joint])))
    return joints


def state_sample(data, actuators):
    joints = [
        {"index": index, "name": name, "q_rad": float(data.qpos[qpos]),
         "dq_rad_s": float(data.qvel[dof]),
         "sim_actuator_torque_nm": float(data.qfrc_actuator[dof]),
         "temperature_casing_c": None, "temperature_winding_c": None}
        for index, (name, qpos, dof) in enumerate(actuators)
    ]
    return {
        "source": "mujoco", "sim_time_s": float(data.time), "joints": joints,
        "imu": {"temperature_c": None}, "bms": None, "motor_bus_voltage_v": None,
    }


class SimStateRecorder:
    """Sample the same MjData that the walking policy steps, at 10 Hz in sim time."""

    def __init__(self, model, run_dir):
        self.joints = actuator_joints(model)
        self.path = Path(run_dir) / "state"
        self.path.mkdir(parents=True, exist_ok=False)
        self.stream = (self.path / "samples.jsonl").open("x", encoding="utf-8")
        self.last_time = None
        self.metadata = {
            "schema_version": 1, "source": "mujoco", "part": "state",
            "run_id": self.path.parent.name, "clock_domain": "simulation_time_s",
            "joint_count": len(self.joints), "target_sample_hz": 10,
            "sample_count": 0, "complete": False,
        }
        try:
            self._write_manifest()
        except Exception:
            self.stream.close()
            raise

    def _write_manifest(self):
        temporary = self.path / ".manifest.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path / "manifest.json")

    def sample(self, data, *, force=False):
        now = float(data.time)
        if self.last_time == now or (not force and self.last_time is not None and now - self.last_time < 0.1 - 1e-9):
            return
        sample = state_sample(data, self.joints)
        self.stream.write(json.dumps(sample, allow_nan=False, separators=(",", ":")) + "\n")
        self.stream.flush()
        self.metadata["sample_count"] += 1
        self.last_time = now

    def close(self):
        if not self.stream.closed:
            self.stream.close()
            self.metadata["complete"] = True
            self._write_manifest()
