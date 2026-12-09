# Author: Codex (IIC)
"""Dump the existing lab controller and compiled model at reset. Run in the SIM container."""
import hashlib
import json
from pathlib import Path
import platform
import re

import mujoco
import numpy as np
import onnxruntime

from simulation.policy.rollout import DEFAULT_MODEL, JOINTS, SIGNS, StairPolicy, VirtualG1

xml = Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")
urdf = Path("/opt/unitree_rl_gym/resources/robots/g1_description/g1_29dof.urdf")
mapping = xml.with_name("g1_joint_index_dds.md")
model = StairPolicy(DEFAULT_MODEL)
robot = VirtualG1(xml, "stairs", model.cfg, {"step_height": 0.05})
m = robot.model
d = robot.data
root = m.body("pelvis").id
limits_file = Path("docs/experiments/2026-12-07-paper-original/edu29-limits.json")
limits = json.loads(limits_file.read_text())
dds_section = mapping.read_text().split("### 29DOF", 1)[1].split("###", 1)[0]
dds = {int(idx): (pr.strip(" *"), ab.strip(" *"))
       for idx, pr, ab in re.findall(r"\|\s*(\d+)\s*\|([^|]+)\|([^|]+)\|", dds_section)}
assert set(dds) == set(range(29))
joints = []
for sdk, prior in enumerate(limits):
    name = prior["joint"]
    i = JOINTS.index(name)
    j = m.joint(name).id
    bounds = [robot.limits.lower[i], robot.limits.upper[i], robot.limits.velocity[i], robot.limits.effort[i]]
    assert np.array_equal(bounds, [prior[k] for k in ("lower_rad", "upper_rad", "max_speed_rad_s", "max_torque_nm")])
    assert robot.motor[i] == sdk
    joints.append(dict(name=name, sdk=sdk, mode_pr_0=dds[sdk][0], mode_ab_1=dds[sdk][1],
                       actor_index=i, actor_to_mj_sign=int(SIGNS[i]), mj_joint_id=j,
                       qpos_index=int(robot.qidx[i]), dof_index=int(robot.vidx[i]),
                       axis_local_xyz=m.jnt_axis[j].tolist(), lower_rad=bounds[0], upper_rad=bounds[1],
                       max_speed_rad_s=bounds[2], max_torque_nm=bounds[3],
                       target_delta_rad_per_20ms=bounds[2]*0.02,
                       q_default_actor_rad=robot.default[i], q_default_mj_rad=d.qpos[robot.qidx[i]],
                       kp_nm_rad=robot.kp[i], kd_nm_s_rad=robot.kd[i], action_scale_rad=robot.action_scale[i]))
bodies = []
for b in np.flatnonzero(m.body_rootid == root):
    bodies.append(dict(link=m.body(b).name, mass_kg=m.body_mass[b], ipos_m=m.body_ipos[b].tolist(),
                       iquat_wxyz=m.body_iquat[b].tolist(), inertia_kg_m2=m.body_inertia[b].tolist()))
foot_geoms = []
for b in robot.feet:
    for g in np.flatnonzero((m.geom_bodyid == b) & ((m.geom_contype | m.geom_conaffinity) != 0)):
        foot_geoms.append(dict(link=m.body(b).name, geom_id=int(g),
                               geom_type=mujoco.mjtGeom(m.geom_type[g]).name, pos_local_m=m.geom_pos[g].tolist(),
                               size_m=m.geom_size[g].tolist(), friction=m.geom_friction[g].tolist(),
                               condim=int(m.geom_condim[g])))
inputs = (xml, urdf, mapping, DEFAULT_MODEL/"params/env.yaml", limits_file)
report = dict(
    scope="LAB_SIM_RESET_NO_PHYSICS_STEP", python=platform.python_version(), mujoco=mujoco.__version__,
    onnxruntime=onnxruntime.__version__, sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
    course=robot.truth, friction_tread=m.geom_friction[m.geom("iic_tread_1").id].tolist(),
    timestep_s=m.opt.timestep, model_total_mass_kg=mujoco.mj_getTotalmass(m), pelvis_xyz_m=d.xpos[root].tolist(),
    initial_com_world_m=d.subtree_com[root].tolist(), camera=robot.camera.report(), bodies=bodies,
    foot_geoms=foot_geoms, joints=joints)
print(json.dumps(report, indent=2, allow_nan=False))
