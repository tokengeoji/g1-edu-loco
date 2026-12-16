# Author: Codex (IIC)
"""Validate the simulated robot against Unitree's pinned G1 29-DoF model."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np


ROBOT_XML = Path("unitree_robots/g1/g1_29dof.xml")
ROBOT_SHA256 = "423e28bd718b19f7a65cda539b6f794ddbb268b4b9bdbd85f4bd982b30729617"


def _reference_file():
    installed = Path("/opt/unitree_mujoco") / ROBOT_XML
    vendored = Path(__file__).resolve().parents[1] / "vendor/unitree_mujoco" / ROBOT_XML
    return installed if installed.is_file() else vendored


@lru_cache(maxsize=1)
def _reference(path=None):
    path = _reference_file() if path is None else Path(path)
    if sha256(path.read_bytes()).hexdigest() != ROBOT_SHA256:
        raise ValueError("The reference G1 MJCF differs from the pinned Unitree model")
    return mujoco.MjModel.from_xml_path(str(path))


def _check_fields(model, reference, actual, expected, fields, element):
    for field in fields.split():
        a, b = getattr(model, field)[actual], getattr(reference, field)[expected]
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=1e-12):
            raise ValueError(f"G1 {element} differs from Unitree {field}")


def _check_subset(actual, expected, element, names):
    outside = (actual[:, 0] < expected[:, 0]) | (actual[:, 1] > expected[:, 1])
    if np.any(outside):
        i = np.flatnonzero(outside)[0]
        raise ValueError(f"Scene {names[i]} {element} {actual[i].tolist()} widens "
                         f"the pinned Unitree {ROBOT_XML.name} bounds {expected[i].tolist()}")


def _collision_geoms(model, body):
    return np.flatnonzero((model.geom_bodyid == body) & ((model.geom_contype | model.geom_conaffinity) != 0))


def _mesh_rows(model, mesh, kind):
    start = getattr(model, f"mesh_{kind}adr")[mesh]
    count = getattr(model, f"mesh_{kind}num")[mesh]
    return getattr(model, f"mesh_{kind}")[start:start + count]


def verify_robot_model(model, reference_xml=None):
    reference = _reference(reference_xml)
    # Resolve names independently: inserting world terrain shifts geom and mesh IDs.
    expected_bodies = np.arange(1, reference.nbody)
    joint_names = [reference.joint(i).name for i in range(reference.njnt)]
    motor_names = [reference.actuator(i).name for i in range(reference.nu)]
    try:
        bodies = [model.body(reference.body(i).name).id for i in expected_bodies]
        joints = [model.joint(name).id for name in joint_names]
        motors = [model.actuator(name).id for name in motor_names]
    except KeyError as exc:
        raise ValueError(f"G1 scene is missing a link, joint or motor from {ROBOT_XML.name}: {exc}") from exc
    expected_joints = np.arange(reference.njnt)
    robot_bodies = set(np.flatnonzero(model.body_rootid == model.body("pelvis").id))
    for i in robot_bodies.difference(bodies):
        if model.body_mass[i] or model.body_jntnum[i] or _collision_geoms(model, i).size:
            raise ValueError(f"Extra physical link on G1: {model.body(i).name}")
    _check_fields(model, reference, bodies, expected_bodies,
                  "body_pos body_quat body_ipos body_iquat body_inertia body_mass body_gravcomp "
                  "body_jntnum body_dofnum body_plugin", "links")
    _check_fields(model, reference, joints, expected_joints,
                  "jnt_type jnt_pos jnt_stiffness jnt_solref jnt_solimp jnt_margin", "joints")
    _check_subset(model.jnt_range[joints], reference.jnt_range, "joint range", joint_names)
    _check_subset(model.actuator_ctrlrange[motors], reference.actuator_ctrlrange, "motor torque", motor_names)
    if not np.array_equal(model.actuator_trnid[motors, 0], np.array(joints)[reference.actuator_trnid[:, 0]]):
        raise ValueError("A G1 motor drives a different joint than in the Unitree model")

    for j, r in zip(joints, expected_joints):
        if model.body(model.jnt_bodyid[j]).name != reference.body(reference.jnt_bodyid[r]).name:
            raise ValueError(f"G1 joint is attached to a different link: {reference.joint(r).name}")
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            _check_fields(model, reference, model.jnt_qposadr[j], reference.jnt_qposadr[r],
                          "qpos0 qpos_spring", reference.joint(r).name)

    for b, r in zip(bodies, expected_bodies):
        link = reference.body(r).name
        if model.body(model.body_parentid[b]).name != reference.body(reference.body_parentid[r]).name:
            raise ValueError(f"G1 link has a different parent: {link}")
        _check_fields(model, reference, np.flatnonzero(model.dof_bodyid == b), np.flatnonzero(reference.dof_bodyid == r),
                      "dof_armature dof_damping dof_frictionloss dof_solref dof_solimp", link)
        geoms, original = _collision_geoms(model, b), _collision_geoms(reference, r)
        _check_fields(model, reference, geoms, original,
                      "geom_type geom_size geom_pos geom_quat geom_contype geom_conaffinity geom_condim "
                      "geom_friction geom_solmix geom_solref geom_solimp geom_margin geom_gap geom_priority geom_fluid", link)
        for g, src in zip(geoms, original):
            if reference.geom_type[src] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            m, ref_mesh = model.geom_dataid[g], reference.geom_dataid[src]
            for kind in ("vert", "face"):
                if not np.array_equal(_mesh_rows(model, m, kind), _mesh_rows(reference, ref_mesh, kind)):
                    raise ValueError(f"G1 collision mesh differs from Unitree: {link}")

    # The original robot has no explicit contact pairs or contact exclusions.
    for g1, g2 in zip(model.pair_geom1, model.pair_geom2):
        if model.geom_bodyid[g1] in robot_bodies or model.geom_bodyid[g2] in robot_bodies:
            raise ValueError("G1 contact pair overrides the Unitree contact settings")
    for pair in model.exclude_signature:
        if (pair >> 16) in robot_bodies or (pair & 0xffff) in robot_bodies:
            raise ValueError("G1 contact exclusion differs from the Unitree model")
    attachments = {mujoco.mjtObj.mjOBJ_BODY: np.arange(model.nbody), mujoco.mjtObj.mjOBJ_SITE: model.site_bodyid,
                   mujoco.mjtObj.mjOBJ_JOINT: model.jnt_bodyid}
    for constraint, kind, i, j in zip(model.eq_type, model.eq_objtype, model.eq_obj1id, model.eq_obj2id):
        if constraint == mujoco.mjtEq.mjEQ_JOINT:
            kind = mujoco.mjtObj.mjOBJ_JOINT
        if kind in attachments and any(attachments[kind][idx] in robot_bodies for idx in (i, j) if idx >= 0):
            raise ValueError("The scene adds an equality constraint to the G1")
    wraps = {mujoco.mjtWrap.mjWRAP_JOINT: model.jnt_bodyid, mujoco.mjtWrap.mjWRAP_SITE: model.site_bodyid,
             mujoco.mjtWrap.mjWRAP_SPHERE: model.geom_bodyid, mujoco.mjtWrap.mjWRAP_CYLINDER: model.geom_bodyid}
    for kind, i in zip(model.wrap_type, model.wrap_objid):
        if kind in wraps and wraps[kind][i] in robot_bodies:
            raise ValueError("The scene attaches an additional tendon to the G1")
