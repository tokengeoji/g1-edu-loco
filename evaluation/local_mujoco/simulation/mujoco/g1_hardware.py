# Author: Codex (IIC)
"""Joint-side limits for the project's Unitree G1 EDU 29-axis simulations."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

if __package__:
    from .g1_model_check import verify_robot_model
else:
    from g1_model_check import verify_robot_model


URDF_RELATIVE = Path("resources/robots/g1_description/g1_29dof.urdf")
URDF_SHA256 = "f055210bb33df3513a639573c6886ebd18f52fc70b507ef18930b51efb82cf2e"

# G1 EDU product specifications (https://www.unitree.com/g1/). Apply these
# in the named joint's local axes; the right hip roll axis mirrors the left.
EDU_ANGLES_DEG = {
    "waist_yaw_joint": (-155, 155), "waist_roll_joint": (-30, 30), "waist_pitch_joint": (-30, 30),
    "left_hip_roll_joint": (-30, 170), "right_hip_roll_joint": (-170, 30),
}
for side in ("left", "right"):
    for joint, bounds in (("knee", (0, 165)), ("hip_pitch", (-154, 154)), ("hip_yaw", (-158, 158)),
                          ("wrist_pitch", (-92.5, 92.5)), ("wrist_yaw", (-92.5, 92.5))):
        EDU_ANGLES_DEG[f"{side}_{joint}_joint"] = bounds


@dataclass(frozen=True)
class G1JointLimits:
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray

    @classmethod
    def from_model(cls, model, joint_names, urdf_path=None, *, reference_xml=None):
        if urdf_path is None:
            installed = Path("/opt/unitree_rl_gym") / URDF_RELATIVE
            vendored = Path(__file__).resolve().parents[1] / "vendor/unitree_rl_gym" / URDF_RELATIVE
            urdf_path = installed if installed.is_file() else vendored
        source = Path(urdf_path).read_bytes()
        if sha256(source).hexdigest() != URDF_SHA256:
            raise ValueError("G1 hardware limits require the pinned Unitree 29-axis URDF")
        joints = {j.get("name"): j for j in ElementTree.fromstring(source).findall("joint[@type='revolute']")}
        names = tuple(joint_names)
        if len(names) != 29 or set(names) != joints.keys() or model.nu != 29:
            raise ValueError("Expected one motor for each named G1 EDU joint")
        verify_robot_model(model, reference_xml)
        disabled = mujoco.mjtDisableBit
        if model.opt.disableflags & (disabled.mjDSBL_CONSTRAINT | disabled.mjDSBL_LIMIT | disabled.mjDSBL_CLAMPCTRL):
            raise ValueError("G1 hardware checks require active joint and control limits")

        rows = []
        for name in names:
            j = model.joint(name).id
            motors = np.flatnonzero(model.actuator_trnid[:, 0] == j)
            if len(motors) != 1:
                raise ValueError(f"Expected one joint motor for {name}")
            a = motors.item()
            axis = np.fromstring(joints[name].find("axis").get("xyz"), sep=" ")
            if (model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or not model.jnt_limited[j]
                    or not np.allclose(model.jnt_axis[j], axis, rtol=0, atol=1e-8)
                    or model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT
                    or not model.actuator_ctrllimited[a] or not np.array_equal(model.actuator_gear[a], [1, 0, 0, 0, 0, 0])
                    or model.actuator_gaintype[a] != mujoco.mjtGain.mjGAIN_FIXED or model.actuator_gainprm[a, 0] != 1
                    or model.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_NONE
                    or model.actuator_dyntype[a] != mujoco.mjtDyn.mjDYN_NONE):
                raise ValueError(f"Expected a limited, direct joint torque motor in Unitree axes for {name}")
            bound = joints[name].find("limit").attrib
            lo, hi = model.jnt_range[j]
            lower, upper = max(lo, float(bound["lower"])), min(hi, float(bound["upper"]))
            if name in EDU_ANGLES_DEG:
                product_lo, product_hi = np.deg2rad(EDU_ANGLES_DEG[name])
                lower, upper = max(lower, product_lo), min(upper, product_hi)
            velocity = float(bound["velocity"])
            # Unitree RL MJLab assigns its 20 rad/s 7520-22 motor to hip roll.
            if name.endswith("_hip_roll_joint"):
                velocity = min(velocity, 20.0)
            effort = float(bound["effort"])
            if name.endswith("_knee_joint"):
                effort = min(effort, 120.0)  # EDU product limit; the URDF lists 139 Nm.
            ranges = [model.actuator_ctrlrange[a]]
            if model.actuator_forcelimited[a]:
                ranges.append(model.actuator_forcerange[a])
            if model.jnt_actfrclimited[j]:
                ranges.append(model.jnt_actfrcrange[j])
            for minimum, maximum in ranges:
                if not np.isfinite([minimum, maximum]).all() or not minimum < 0 < maximum:
                    raise ValueError(f"Invalid torque range for {name}")
                effort = min(effort, -minimum, maximum)
            if not np.isfinite([lo, hi, lower, upper, velocity, effort]).all() or lower >= upper or min(velocity, effort) <= 0:
                raise ValueError(f"Invalid or disjoint hardware limits for {name}")
            rows.append((j, a, lower, upper, velocity, effort))
        # Set the engine's stops on this in-memory scene too. No asset file is rewritten.
        for j, a, lower, upper, _, effort in rows:
            model.jnt_range[j] = (lower, upper)
            model.actuator_ctrlrange[a] = (-effort, effort)
        # An automatic reset on numerical failure would mask the rejected state.
        model.opt.disableflags |= disabled.mjDSBL_AUTORESET
        return cls(*np.array([r[2:] for r in rows]).T)

    def limit_position_commands(self, target, previous_target, dt):
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(target).all() or not np.isfinite(previous_target).all():
            raise ValueError("Non-finite joint command or invalid time step")
        delta = self.velocity * dt
        return np.clip(np.clip(target, previous_target - delta, previous_target + delta), self.lower, self.upper)

    def limit_effort(self, effort, joint_velocity):
        if not np.isfinite(effort).all() or not np.isfinite(joint_velocity).all():
            raise ValueError("Non-finite motor torque or velocity")
        limited = np.clip(effort, -self.effort, self.effort)
        driving = ((joint_velocity >= self.velocity) & (limited > 0)) | ((joint_velocity <= -self.velocity) & (limited < 0))
        return np.where(driving, 0.0, limited)


class G1LimitAudit:
    """Track the largest excursion, including the first rejected candidate state."""

    def __init__(self, joint_names):
        self.names = tuple(joint_names)
        self.peaks = {key: {"max_excess": 0.0, "joint": None} for key in
                      ("position_rad", "velocity_rad_s", "actuator_torque_nm")}
        self.valid = True

    def observe(self, limits, position, velocity, torque):
        excess = (np.maximum(limits.lower - position, position - limits.upper),
                  np.abs(velocity) - limits.velocity, np.abs(torque) - limits.effort)
        valid = True
        for peak, values in zip(self.peaks.values(), excess):
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                peak.update(max_excess=None, joint=self.names[bad[0]])
                valid = False
                continue
            j = int(np.argmax(values))
            if values[j] > 0:
                valid = False
                if peak["max_excess"] is not None and values[j] > peak["max_excess"]:
                    peak.update(max_excess=float(values[j]), joint=self.names[j])
        self.valid = self.valid and valid
        return valid

    def report(self):
        return {"state_within_limits": self.valid, **{key: item.copy() for key, item in self.peaks.items()}}


class G1StepCheckpoint:
    """Restore the entire last accepted integration state after a rejected step."""

    def __init__(self, model):
        self.model = model
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(model, self.spec))

    def save(self, data):
        mujoco.mj_getState(self.model, data, self.state, self.spec)

    def restore(self, data):
        mujoco.mj_setState(self.model, data, self.state, self.spec)
        mujoco.mj_forward(self.model, data)
