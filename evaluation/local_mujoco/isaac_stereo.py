"""Offscreen stereo fallback for Isaac Lab 2.3.0 when RTX SceneDB cannot start.

Only the renderer changes. The trainer's VectorStairDepth.read handles relative
eye poses, occlusion matching, field-of-view checks, depth range and output.
Isaac Lab's physical articulation and scene USD supply the actual geometry.
"""
import math
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from simulation.isaaclab.stair_vector_depth import (
    CAMERA_RANGE_M, DEPTH_VGA_HFOV_DEG, DEPTH_VGA_VFOV_DEG, STEREO_BASELINE_M,
    VectorStairDepth, stereo_profile,
)


@wp.kernel
def _rays(poses: wp.array3d(dtype=float),
          eyes: wp.array3d(dtype=float),
          links: wp.array(dtype=wp.uint64),
          floors: wp.array(dtype=wp.uint64),
          offsets: wp.array(dtype=wp.vec3),
          slots: wp.array(dtype=wp.int64),
          focal: float, near: float, far: float,
          depths: wp.array4d(dtype=float)):
    # Only these rows are consumed by the training stereo matcher. Keep
    # the complete 192-column right scanline for the reprojection lookup.
    i, eye, r, col = wp.tid()
    row = 3 * r + 1
    lane = int(slots[i])
    pos = wp.vec3(eyes[lane, eye, 0], eyes[lane, eye, 1], eyes[lane, eye, 2])
    rot = wp.quat(eyes[lane, eye, 4], eyes[lane, eye, 5], eyes[lane, eye, 6], eyes[lane, eye, 3])
    # The 'world' camera convention has +X forward, +Y left, +Z up.
    local = wp.vec3(1.0, (95.5 - float(col)) / focal, (53.5 - float(row)) / focal)
    scale = wp.length(local)
    direction = wp.quat_rotate(rot, local / scale)
    origin = pos + direction * (near * scale)
    closest = (far - near) * scale
    terrain = wp.mesh_query_ray(floors[lane], origin - offsets[lane], direction, closest)
    if terrain.result:
        closest = terrain.t
    for b in range(links.shape[0]):
        p = wp.vec3(poses[lane, b, 0], poses[lane, b, 1], poses[lane, b, 2])
        q = wp.quat(poses[lane, b, 4], poses[lane, b, 5], poses[lane, b, 6], poses[lane, b, 3])
        hit = wp.mesh_query_ray(links[b], wp.quat_rotate_inv(q, origin - p),
                                 wp.quat_rotate_inv(q, direction), closest)
        if hit.result:
            closest = hit.t
    depths[lane, eye, row, col] = near + closest / scale if closest < (far - near) * scale else wp.inf


def _mesh(parts, device):
    points, faces = [], []
    offset = 0
    for p, f in parts:
        points.append(p)
        faces.append(f.reshape(-1) + offset)
        offset += len(p)
    if not points:
        raise RuntimeError("No visible triangles on this G1 link")
    return wp.Mesh(points=wp.array(np.concatenate(points), dtype=wp.vec3, device=device),
                   indices=wp.array(np.concatenate(faces), dtype=wp.int32, device=device))


def _course_mesh(course, device):
    # Exactly the static ground and visual boxes used by stair_env.spawn_course.
    signs = np.asarray([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                        [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]])
    faces = np.asarray([[0,2,1], [0,3,2], [4,5,6], [4,6,7], [0,1,5], [0,5,4],
                        [1,2,6], [1,6,5], [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
    ground = dict(pos=(1.5, 0., course.truth["ground_z_m"] - .25), size=(4., 3.9, .25))
    parts = [(signs * b["size"] + b["pos"], faces) for b in (ground, *course.boxes)]
    return _mesh(parts, device)


def _link_meshes(env, device):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    for name in env.robot.body_names:
        link = env.stage.GetPrimAtPath(f"{env.robot_prim_path}/{name}")
        link_from_world = cache.GetLocalToWorldTransform(link).GetInverse()
        parts = []
        for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            if mesh.ComputePurpose() not in ("default", "render") or mesh.ComputeVisibility() == "invisible":
                continue
            if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
                raise RuntimeError(f"Expected triangles at {prim.GetPath()}")
            transform = np.asarray(cache.GetLocalToWorldTransform(prim) * link_from_world)
            points = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            parts.append((points, faces))
        yield _mesh(parts, device)


class _Eye:
    """The subset of TiledCamera consumed by VectorStairDepth.read."""
    def __init__(self, storage, output, intrinsics):
        self.pose = storage
        self.frame = torch.zeros(len(storage), device=storage.device, dtype=torch.long)
        self.data = SimpleNamespace(pos_w=storage[:, :3], quat_w_world=storage[:, 3:],
                                    intrinsic_matrices=intrinsics,
                                    output={"distance_to_image_plane": output[..., None]})

    def set_world_poses(self, xyz, orientation, env_ids, convention):
        if convention != "world":
            raise ValueError("Expected a world-convention camera")
        self.pose[env_ids] = torch.cat((xyz, orientation), dim=1)

    def update(self, dt, force_recompute):
        self.frame += 1


class RaycastStereo(VectorStairDepth):
    """Cast both pinhole eyes against the lane and each moving G1 visual mesh."""

    def __init__(self, num_envs, camera_cfg, device, courses):
        from isaaclab.utils.math import quat_apply

        self.num_envs = num_envs
        self.device = torch.device(device)
        self.stereo_filter = stereo_profile()
        self.lane_z = None
        self.links = None
        self.env = None  # supplied by the owner once StairVectorEnv.__init__ has finished
        p = camera_cfg["pattern_cfg"]
        self.h, self.w = p["height"], p["width"]
        if (self.h, self.w) != (36, 64) or len(courses) != num_envs:
            raise ValueError("Expected the 64x36 release grid and one course per lane")
        if not math.isclose(p["vertical_aperture"] / p["horizontal_aperture"], self.h / self.w, rel_tol=1e-3):
            raise ValueError("Expected square pixels")
        # Isaac Lab Camera._update_intrinsic_matrices reads float USD attributes,
        # computing fy = fx from the horizontal aperture at 3x resolution.
        self.focal = float(np.float32(3 * self.w * float(np.float32(p["focal_length"]))
                                      / float(np.float32(p["horizontal_aperture"]))))
        intrinsics = torch.tensor([[self.focal, 0., 96.], [0., self.focal, 54.], [0., 0., 1.]],
                                  device=self.device).expand(num_envs, -1, -1)
        self.near, self.far = camera_cfg["min_distance"], CAMERA_RANGE_M[1] + .1
        mount = torch.tensor(camera_cfg["offset"]["pos"], device=self.device)
        self.rotation = torch.tensor(camera_cfg["offset"]["rot"], device=self.device)
        self.rotation /= self.rotation.norm()
        baseline = self.rotation.new_tensor((0., -STEREO_BASELINE_M, 0.))
        self.offsets = (mount, mount + quat_apply(self.rotation, baseline))
        self.eye_tan_x = math.tan(math.radians(DEPTH_VGA_HFOV_DEG / 2))
        self.eye_tan_y = math.tan(math.radians(DEPTH_VGA_VFOV_DEG / 2))
        self.row_index = 3 * torch.arange(self.h, device=self.device) + 1
        cols = 3 * torch.arange(self.w, device=self.device) + 1
        self.row, self.col = torch.meshgrid(self.row_index, cols, indexing="ij")
        self.eyes = torch.zeros((num_envs, 2, 7), device=self.device)
        self.depths = torch.full((num_envs, 2, 108, 192), torch.inf, device=self.device)
        self.cameras = [_Eye(self.eyes[:, i], self.depths[:, i], intrinsics) for i in range(2)]
        slots = torch.arange(num_envs, device=self.device)
        self.view_indices = slots, slots
        self.courses = courses

    def reset(self):
        if self.links is None:
            device = str(self.device)
            self.links = list(_link_meshes(self.env, device))
            self.floors = [_course_mesh(c, device) for c in self.courses]
            self.link_ids = wp.array([m.id for m in self.links], dtype=wp.uint64, device=device)
            self.floor_ids = wp.array([m.id for m in self.floors], dtype=wp.uint64, device=device)
            self.world_offsets = wp.array([(0., float(y), float(z)) for y,z in zip(self.env.lanes, self.env.lane_z)],
                                          dtype=wp.vec3, device=device)
            wp.synchronize_device(device)
            print(f"[G1] Warp stereo · {len(self.links)} USD link meshes · 192x108 per eye · fx={self.focal:.5f}",
                  flush=True)
        for eye in self.cameras:
            eye.frame.zero_()

    def read(self, sim, torso_pose, ids=None):
        slots = self.view_indices[0] if ids is None else self.view_indices[0][ids]

        def render():
            poses = self.env.robot.data.body_link_pose_w.contiguous()
            stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
            wp.launch(_rays, dim=(len(slots), 2, self.h, 3 * self.w), device=str(self.device), stream=stream,
                      inputs=[wp.from_torch(poses), wp.from_torch(self.eyes), self.link_ids, self.floor_ids,
                              self.world_offsets, wp.from_torch(slots), self.focal, self.near, self.far],
                      outputs=[wp.from_torch(self.depths)])

        return super().read(SimpleNamespace(render=render), torso_pose, ids)
