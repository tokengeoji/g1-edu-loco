# Author: Codex (IIC)
"""Single-articulation Isaac Lab stair environment with guarded 2 ms transitions."""
from dataclasses import asdict
import math

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.utils.math import convert_quat, matrix_from_quat, quat_apply, quat_apply_inverse, quat_mul
from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG

from simulation.isaaclab.stair_contact_motion import ContactMotion, configured_estimator
from simulation.isaaclab.stair_contacts import (
    FOOT_NAMES, MIN_TOP_NORMAL_Z, check_contact_buffer, check_contact_view, enable_cpu_contact_reports,
    peak_body_contact,
    terrain_collision_inventory, terrain_contact_links, torso_forward_projection, upward_normal_load,
)
from simulation.isaaclab.stair_course import Contact, CourseTracker
from simulation.isaaclab.stair_dynamics import configured_reset_profile
from simulation.isaaclab.stair_sole_geometry import sole_lower_z, sole_tensors
from simulation.isaaclab.stair_policy import JointControl
from simulation.isaaclab.stair_lane_layout import lane_center_y, lane_elevation, lane_layout
from simulation.mujoco.depth_profile import (
    CAMERA_RANGE_M, DEPTH_VGA_HFOV_DEG, DEPTH_VGA_VFOV_DEG, STEREO_BASELINE_M,
)

DT = 0.002
POLICY_TICKS = 10
ROBOT_PATH = "/World/Robot"


class StereoDepth:
    """Read axial RTX depth and reject pixels without agreement in the second eye."""

    def __init__(self, camera_cfg, device):
        from isaaclab.sensors import Camera, CameraCfg

        self.device = device
        pattern = camera_cfg["pattern_cfg"]
        self.h, self.w = pattern["height"], pattern["width"]
        offset = torch.tensor(camera_cfg["offset"]["pos"], device=device)
        self.rotation = torch.tensor(camera_cfg["offset"]["rot"], device=device)
        self.rotation /= self.rotation.norm()
        # Sample at the center of each 3x3 tile for the 64x36 policy grid.
        # The denser right image limits the reprojection error on depth edges.
        self.cameras = []
        right_offset = offset + quat_apply(
            self.rotation, torch.tensor([0, -STEREO_BASELINE_M, 0], device=device)
        )
        self.offsets = (offset, right_offset)
        for side in ("Left", "Right"):
            cfg = CameraCfg(
                prim_path=f"/World/StairDepth{side}",
                update_period=0, width=3 * self.w, height=3 * self.h,
                data_types=["distance_to_image_plane"], depth_clipping_behavior="none",
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=pattern["focal_length"],
                    horizontal_aperture=pattern["horizontal_aperture"],
                    vertical_aperture=pattern["vertical_aperture"],
                    clipping_range=(camera_cfg["min_distance"], CAMERA_RANGE_M[1] + 0.1),
                ),
            )
            self.cameras.append(Camera(cfg))
        row, col = torch.meshgrid(
            torch.arange(self.h, device=device), torch.arange(self.w, device=device), indexing="ij"
        )
        self.row, self.col = 3 * row + 1, 3 * col + 1
        self.eye_tan_x = math.tan(math.radians(DEPTH_VGA_HFOV_DEG / 2))
        self.eye_tan_y = math.tan(math.radians(DEPTH_VGA_VFOV_DEG / 2))

    def initialize_render_metadata(self):
        import omni.replicator.core as rep

        self.parameters = []
        for camera in self.cameras:
            annotator = rep.AnnotatorRegistry.get_annotator("camera_params")
            annotator.attach(camera.render_product_paths)
            self.parameters.append(annotator)

    def reset(self):
        for camera in self.cameras:
            camera.reset()

    def read(self, sim, torso_pose):
        # Camera prim poses below a simulated rigid body can be stale in USD
        # with Fabric enabled. Set the two world poses from live link tensors.
        rotation = quat_mul(torso_pose[3:], self.rotation)
        positions = [torso_pose[:3] + quat_apply(torso_pose[3:], offset) for offset in self.offsets]
        for camera, xyz in zip(self.cameras, positions):
            camera.set_world_poses(xyz[None], rotation[None], convention="world")
        sim.render()
        images = []
        view_matrices = []
        basis = matrix_from_quat(rotation).cpu().numpy()
        # Replicator view matrix maps world to OpenGL camera space (row vectors).
        # Camera +X/+Y/+Z becomes OpenGL -Z/-X/+Y.
        expected_gl = np.stack((-basis[:, 1], basis[:, 2], -basis[:, 0]))
        for annotator, xyz in zip(self.parameters, positions):
            view = np.asarray(annotator.get_data()["cameraViewTransform"]).reshape(4, 4)
            camera_to_world = np.linalg.inv(view)
            if (not np.allclose(camera_to_world[3, :3], xyz.cpu().numpy(), rtol=0., atol=1e-4)
                    or not np.allclose(camera_to_world[:3, :3], expected_gl, rtol=0., atol=1e-4)):
                raise RuntimeError(f"RTX camera view is stale or misaligned: {camera_to_world.tolist()}")
            view_matrices.append(view)
        for camera in self.cameras:
            camera.update(0, force_recompute=True)
            images.append(camera.data.output["distance_to_image_plane"][0, ..., 0])
        left, right = images
        k = self.cameras[0].data.intrinsic_matrices[0]
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        z = left[self.row, self.col]
        u = (self.col + 0.5 - cx) / fx
        v = (self.row + 0.5 - cy) / fy
        right_u = u - STEREO_BASELINE_M / z
        right_col = torch.nan_to_num(right_u * fx + cx, nan=-1., posinf=-1., neginf=-1.).floor().long()
        right_z = right[self.row, right_col.clamp(0, right.shape[1] - 1)]
        # A quantized pixel center is used in the other image. Reject edges where
        # the two axial samples disagree by more than six 1 mm quantization bins.
        valid = (
            torch.isfinite(z) & (z >= CAMERA_RANGE_M[0]) & (z <= CAMERA_RANGE_M[1])
            & (u.abs() <= self.eye_tan_x) & (v.abs() <= self.eye_tan_y)
            & (right_u.abs() <= self.eye_tan_x) & (right_col >= 0) & (right_col < right.shape[1])
            & ((right_z - z).abs() <= .006)
        )
        raw = z.masked_fill(~valid, torch.nan)
        return raw, dict(
            left_pose_w=torch.cat((positions[0], rotation)), dense_intrinsics=k,
            render_view_world_to_opengl=view_matrices,
            render_frame_ids=[int(camera.frame[0]) for camera in self.cameras],
            left_axial_m=z, right_axial_m=right_z,
        )


def spawn_course(index, course):
    path = f"/World/Course{index}"
    layout = lane_layout()
    lane = lane_center_y(index, layout)
    elevation = lane_elevation(index, layout)
    # MuJoCo uses 1.0 sliding friction in the LAB model. The actual shoe–stair
    # friction and the equivalence of the two solvers' material laws are UNKNOWN.
    material = sim_utils.RigidBodyMaterialCfg(static_friction=getattr(course, "terrain_static_friction", 1.),
                                              dynamic_friction=getattr(course, "terrain_dynamic_friction", 1.),
                                              restitution=0.)
    ground = dict(name="iic_floor", pos=[1.5, 0., course.truth["ground_z_m"] - .25],
                  size=[4., 3.9, .25], rgba=[.36, .39, .42, 1.])
    paths = {}
    for box in (ground, *course.boxes):
        name = box["name"]
        cfg = sim_utils.CuboidCfg(
            size=tuple(2 * x for x in box["size"]),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(box["rgba"][:3])),
        )
        xyz = tuple(x + offset for x, offset in zip(box["pos"], (0., lane, elevation)))
        prim_path = f"{path}/{name}"
        cfg.func(prim_path, cfg, translation=xyz)
        paths[name] = f"{prim_path}/geometry/mesh"
    from omni.usd import get_context
    from simulation.isaaclab.stair_course import measure_tread_colliders

    measure = getattr(course, "measure_colliders", measure_tread_colliders)
    stage = get_context().get_stage()
    placement = {"lane_z": elevation} if elevation else {}
    course.collider_geometry = measure(stage, paths, course, lane, **placement)
    from pxr import UsdGeom
    first = (course.up_treads or course.down_treads)[0]
    prim = stage.GetPrimAtPath(paths[first])
    measured = float(UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()[1])
    if not math.isfinite(measured) or abs(measured - lane) > 1e-6:
        raise RuntimeError(f"Unexpected physical center for stair lane {index}: {measured}")
    course.collider_geometry.update(lane_layout=layout, lane_world_y_m=measured)
    if layout == "compact-yz-v1":
        course.collider_geometry.update(lane_world_z_m=elevation,
            recorded_pose_and_contact_frame="stage X/Y; Z relative to lane_world_z_m; unchanged axes and units")
    return lane, paths


class StairEnv:
    def __init__(self, courses, policy, usd, device):
        self.lane_z = 0.
        self.slip_estimator = configured_estimator()
        self.policy = policy
        self.device = device
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=DT, device=device, render_interval=POLICY_TICKS,
            render=sim_utils.RenderCfg(antialiasing_mode="Off"),
        ))
        enable_cpu_contact_reports(self.sim)
        self.layouts = [spawn_course(i, course) for i, course in enumerate(courses)]
        cfg = UNITREE_G1_29DOF_CFG.replace(prim_path=ROBOT_PATH)
        cfg.spawn = cfg.spawn.replace(usd_path=str(usd), activate_contact_sensors=True)
        # Keep the inventoried actuator bounds and armatures. The only motor
        # drive is our explicit release PD torque, so zero the built-in gains.
        cfg.actuators = {name: actuator.replace(stiffness=0., damping=0.)
                         for name, actuator in cfg.actuators.items()}
        self.robot = Articulation(cfg)
        self.camera = StereoDepth(policy.cfg["scene"]["camera"], device)
        self.sim.reset()
        self.camera.initialize_render_metadata()
        self.robot.update(DT)
        self.joints = JointControl(policy.cfg, self.robot, device)
        self.torso = self.robot.body_names.index("torso_link")
        self.feet = [self.robot.body_names.index(name) for name in FOOT_NAMES]
        self.ankles = tuple(tuple(self.robot.joint_names.index(f"{side}_ankle_{axis}_joint")
                                  for axis in ("pitch", "roll")) for side in ("left", "right"))
        self.mass_kg = float(self.robot.root_physx_view.get_masses()[0].sum())
        self.view = self.robot.root_physx_view
        self.all_indices = torch.zeros(1, dtype=torch.long, device=device)
        from omni.usd import get_context

        self.stage = get_context().get_stage()
        self.sole_shapes = None
        self.terrain_collision_inventory = terrain_collision_inventory(
            self.stage, ROBOT_PATH, self.robot.body_names,
        )
        self.excluded_foot_links = FOOT_NAMES
        self.terrain_sensor_links = terrain_contact_links(self.terrain_collision_inventory)
        self.contact_views = [self.make_contact_view(paths) for _, paths in self.layouts]
        if any(torch.count_nonzero(getter()).item() for getter in
               (self.view.get_dof_stiffnesses, self.view.get_dof_dampings)):
            raise RuntimeError("Unexpected implicit joint drives")

    def make_contact_view(self, paths):
        sensors = [f"{ROBOT_PATH}/{name}" for name in self.terrain_sensor_links]
        view = self.sim.physics_sim_view.create_rigid_contact_view(
            sensors, [list(paths.values()) for _ in sensors], max_contact_data_count=256,
        )
        check_contact_view(view, sensors, len(paths))
        return list(paths), view

    def contacts(self, motion):
        surfaces, view = self.contact_views[self.layout_index]
        force, points, normals, separation, counts, starts = [
            t.cpu().numpy() for t in view.get_contact_data(dt=DT)
        ]
        if self.lane_z:
            points = points.copy()
            points[:, 2] -= self.lane_z
        check_contact_buffer(counts, starts, view.max_contact_data_count)
        contacts = []
        nonfoot_by_link = {}
        impact = None
        for sensor, surface in zip(*np.nonzero(counts)):
            start = int(starts[sensor, surface])
            end = start + int(counts[sensor, surface])
            if sensor >= len(FOOT_NAMES):
                name = self.terrain_sensor_links[sensor]
                impact = peak_body_contact(impact, name, surfaces[surface], force[start:end, 0], points[start:end],
                                           normals[start:end], separation[start:end, 0])
                load = upward_normal_load(force[start:end, 0], normals[start:end, 2])
                if load > 0.:
                    nonfoot_by_link[name] = nonfoot_by_link.get(name, 0.) + load
                continue
            for i in range(start, end):
                n = normals[i]
                point = points[i]
                normal_n = float(force[i, 0])
                if normal_n > 0:
                    contacts.append(Contact(
                        surfaces[surface], int(sensor), normal_n, float(motion.tangent_speeds(sensor, point[None], n[None])[0]),
                        bool(n[2] >= MIN_TOP_NORMAL_Z), point.tolist(), n.tolist(), float(separation[i, 0]),
                    ))
        return contacts, nonfoot_by_link, impact

    def state(self):
        state = dict(
            root=self.robot.data.root_state_w[0].clone(),
            q=self.robot.data.joint_pos[0].clone(),
            dq=self.robot.data.joint_vel[0].clone(),
            torso_pose=self.robot.data.body_link_pose_w[0, self.torso].clone(),
            torso_vel=self.robot.data.body_link_vel_w[0, self.torso].clone(),
            foot_pose=self.robot.data.body_link_pose_w[0, self.feet].clone(),
            foot_vel=self.robot.data.body_link_vel_w[0, self.feet].clone(),
            torque=self.view.get_dof_actuation_forces()[0].clone(),
        )

        if self.lane_z:
            state["root"][2] -= self.lane_z
            state["torso_pose"][2] -= self.lane_z
            state["foot_pose"][:, 2] -= self.lane_z
        return state

    def write_state(self, root, q, dq, effort):
        if self.lane_z:
            root = root.clone()
            root[2] += self.lane_z
        self.robot.write_root_state_to_sim(root[None])
        self.robot.write_joint_state_to_sim(q[None], dq[None])
        self.set_effort(effort)
        self.sim.forward()
        self.robot.update(0.)

    def set_effort(self, effort):
        self.view.set_dof_actuation_forces(effort[None].contiguous(), self.all_indices)

    def restored_state_error(self, expected):
        root = self.view.get_root_transforms()[0].clone()
        root[2] -= self.lane_z
        values = dict(
            root=torch.cat((root[:3], convert_quat(root[3:], to="wxyz"), self.view.get_root_velocities()[0])),
            q=self.view.get_dof_positions()[0], dq=self.view.get_dof_velocities()[0],
            torque=self.view.get_dof_actuation_forces()[0],
        )
        return {key: float((expected[key] - value).abs().max()) for key, value in values.items()}

    def reset(self, course, index, *, reset_profile=None):
        reset_profile = configured_reset_profile(reset_profile)
        self.layout_index = index
        self.lane = self.layouts[index][0]
        self.lane_z = lane_elevation(index, lane_layout())
        self.tracker = CourseTracker(course, self.mass_kg, self.ankles)
        self.tick = 0
        self.outcome = None
        self.policy.reset()
        self.camera.reset()
        self.robot.reset()
        root = self.robot.data.default_root_state[0].clone()
        q = (self.robot.data.default_joint_pos[0] if reset_profile == "unitree_grounded"
             else self.joints.q_default).clone()
        zeros = torch.zeros_like(q)
        root[1] = self.lane
        self.write_state(root, q, zeros, zeros)
        if reset_profile == "release":
            z = self.policy.cfg["scene"]["robot"]["init_state"]["pos"][2] + course.spawn_floor_z
            observed = self.view.get_link_transforms()[0, self.torso, 2]
        else:
            if self.sole_shapes is None:
                self.sole_shapes = sole_tensors(self.stage, ROBOT_PATH, root)
            z = course.spawn_floor_z
            observed = sole_lower_z(self.robot.data.body_link_pose_w[:, self.feet], self.sole_shapes).amin()
        root[2] += z - (observed - self.lane_z)
        self.write_state(root, q, zeros, zeros)
        state = self.state()
        sole = None if reset_profile == "release" else sole_lower_z(state["foot_pose"][None], self.sole_shapes)[0]
        if abs(float(state["torso_pose"][2] if sole is None else sole.min()) - z) > 1e-5:
            raise RuntimeError("Measured reset height disagrees with the requested physical support reference")
        self.reset_metadata = dict(profile=reset_profile, support_height_m=course.spawn_floor_z,
                                   torso_height_m=float(state["torso_pose"][2]),
                                   sole_clearance_m=None if sole is None else (sole - course.spawn_floor_z).tolist(),
                                   dynamics=self.joints.dynamics.copy())
        if self.joints.violations(state["q"], state["dq"], state["torque"]):
            raise RuntimeError("Reset state violates the effective 29-axis limits")
        self.joints.reset(state["q"])
        self.engine_start = self.sim.current_time_step_index
        return state

    def expose(self, state):
        if self.policy.exposure_due(self.tick):
            pose = state["torso_pose"].clone()
            pose[2] += self.lane_z
            raw, meta = self.camera.read(self.sim, pose)
            raw, processed = self.policy.capture(raw, self.tick)
            return dict(frame_id=self.policy.frame_id, raw_m=raw, processed=processed, **meta)
        return None

    def observe(self, state):
        quat = state["torso_pose"][3:]
        xyz = state["torso_pose"][:3].cpu().numpy().copy()
        xyz[1] -= self.lane
        cmd = torch.as_tensor(self.tracker.velocity_command(xyz), dtype=torch.float32, device=self.device)
        angular = quat_apply_inverse(quat, state["torso_vel"][3:])
        gravity = quat_apply_inverse(quat, quat.new_tensor([0., 0., -1.]))
        q, dq = self.joints.observe(state["q"], state["dq"])
        return dict(command=cmd, **self.policy.observe(self.tick, angular, gravity, cmd, q, dq))

    def act(self, state, log_std=None, *, observation=None):
        if observation is None:
            observation = self.observe(state)
        if observation["observation_tick"] != self.tick:
            raise ValueError("The action observation must match the current accepted physics tick")
        inference = self.policy.sample(observation, log_std)
        mapped, position, applied = self.joints.targets(inference["raw_action"])
        return dict(mapped_target=mapped, position_target=position, applied_target=applied, **inference)

    def integrate(self, before, action):
        if self.outcome:
            raise RuntimeError("Reset is required after a terminal PhysX transition")
        requested, applied = self.joints.effort(before["q"], before["dq"])
        self.set_effort(applied)
        self.sim.step(render=False)
        engine_step = self.sim.current_time_step_index
        if engine_step - self.engine_start != self.tick + 1:
            raise RuntimeError("PhysX advanced outside the single 2 ms candidate step")
        self.robot.update(DT)
        candidate = self.state()
        violations = self.joints.violations(candidate["q"], candidate["dq"], candidate["torque"])
        finite = all(torch.isfinite(t).all().item() for t in candidate.values())
        if not finite:
            violations = violations or [dict(field="nonfinite_body_state")]
        foot_xyz = candidate["foot_pose"][:, :3].cpu().numpy().copy()
        heading = float(torso_forward_projection(candidate["torso_pose"][3:])) if finite else None
        try:
            if finite:
                motion = ContactMotion(self.slip_estimator, before["foot_pose"].cpu().numpy(),
                                       candidate["foot_pose"].cpu().numpy(), before["foot_vel"].cpu().numpy(),
                                       candidate["foot_vel"].cpu().numpy(), DT)
                contacts, nonfoot_by_link, impact = self.contacts(motion)
            else:
                contacts, nonfoot_by_link, impact = [], {}, None
        finally:
            if violations:
                self.write_state(before["root"], before["q"], before["dq"], before["torque"])
        nonfoot_load = sum(nonfoot_by_link.values()) if finite else None
        candidate_tick = self.tick + 1
        restoration = None
        if violations:
            self.outcome = "hardware_limit_exceeded"
            restoration = self.restored_state_error(before)
            if max(restoration.values()) > 1e-5:
                raise RuntimeError(f"PhysX terminal state restoration failed: {restoration}")
            terms = self.tracker.terminate(self.outcome)
        else:
            self.tick = candidate_tick
            xyz = candidate["torso_pose"][:3].cpu().numpy().copy()
            xyz[1] -= self.lane
            foot_xyz[:, 1] -= self.lane
            upright = float(quat_apply(candidate["torso_pose"][3:],
                                       candidate["torso_pose"].new_tensor([0., 0., 1.]))[2])
            risk = self.joints.joint_risk(candidate["q"], candidate["dq"]).cpu().numpy()
            clips = float(((action["mapped_target"] - action["applied_target"]).abs()
                           / (self.joints.speed / 50)).clamp(0., 1.).mean())
            terms, self.outcome = self.tracker.step(
                xyz, candidate["torso_vel"][:3].cpu().numpy(), upright, contacts, risk,
                clips, action["command"].cpu().numpy(), foot_xyz=foot_xyz,
                heading_forward_x=heading, nonfoot_upward_load_n=nonfoot_load,
                nonfoot_support_by_link=nonfoot_by_link, nonfoot_impact=impact,
            )
        return dict(
            candidate_tick=candidate_tick, accepted_tick=self.tick, accepted=not violations,
            engine_step=engine_step, engine_time_s=self.sim.current_time,
            q_before=before["q"], dq_before=before["dq"], candidate=candidate,
            requested_torque=requested, applied_torque=applied,
            foot_contacts=[asdict(contact) for contact in contacts],
            heading_forward_x=heading, nonfoot_upward_load_n=nonfoot_load,
            nonfoot_support_by_link=nonfoot_by_link,
            violations=violations, restoration_max_abs_error=restoration,
            reward_terms=terms, outcome=self.outcome,
        )
