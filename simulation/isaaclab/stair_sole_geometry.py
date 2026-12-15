# Author: Codex (IIC)
"""Native collision geometry and the world support point of each G1 sole."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
import torch

from isaaclab.utils.math import quat_apply_inverse
from simulation.isaaclab.stair_contacts import FOOT_NAMES

def read_sole_shapes(stage, robot):
    """Read enabled native collision primitives, in the frame of each foot link."""
    cache = UsdGeom.XformCache()
    feet = []
    for name in FOOT_NAMES:
        link = stage.GetPrimAtPath(f"{robot}/{name}")
        if not link.IsValid():
            raise RuntimeError(f"Missing USD foot link at {robot}/{name}")
        link_from_world = cache.GetLocalToWorldTransform(link).GetInverse()
        shapes = []
        for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            # Gf uses row vectors. This removes all authored link/robot transforms.
            transform = np.asarray(cache.GetLocalToWorldTransform(prim) * link_from_world)
            linear, shift = transform[:3, :3].copy(), transform[3, :3].copy()
            if not np.isfinite(transform).all():
                raise RuntimeError(f"Nonfinite USD collider transform at {prim.GetPath()}")
            if prim.IsA(UsdGeom.Cube):
                size = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
                sphere = False
            elif prim.IsA(UsdGeom.Sphere):
                size = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
                sphere = True
                gram = linear @ linear.T
                if not np.allclose(gram, np.eye(3) * gram[0, 0], rtol=1e-6, atol=1e-8):
                    raise RuntimeError(f"Nonuniform USD sphere scale at {prim.GetPath()}")
            else:
                raise RuntimeError(f"Unsupported sole collider at {prim.GetPath()}: {prim.GetTypeName()}")
            if not np.isfinite(size) or size <= 0:
                raise RuntimeError(f"Invalid sole collider dimensions at {prim.GetPath()}")
            shapes.append((linear, shift, size, sphere))
        if not shapes:
            raise RuntimeError(f"No enabled sole collider at {robot}/{name}")
        feet.append(shapes)
    return feet


def sole_lower_z(foot_pose, feet):
    """World-up support point of each enabled sole in the live link pose."""
    upwards = foot_pose.new_tensor((0., 0., 1.)).expand(*foot_pose.shape[:-1], 3)
    in_link = quat_apply_inverse(foot_pose[..., 3:], upwards)
    bottom = []
    for index, shapes in enumerate(feet):
        direction = in_link[:, index]
        candidates = []
        for linear, shift, size, sphere in shapes:
            along_world_z = direction @ linear.T
            extension = along_world_z.norm(dim=1) if sphere else along_world_z.abs().sum(dim=1)
            candidates.append(direction @ shift - size * extension)
        bottom.append(foot_pose[:, index, 2] + torch.stack(candidates).amin(dim=0))
    return torch.stack(bottom, dim=1)


def sole_tensors(stage, robot_path, reference):
    shapes = read_sole_shapes(stage, robot_path)
    return [[(reference.new_tensor(linear), reference.new_tensor(shift), size, sphere)
             for linear, shift, size, sphere in foot] for foot in shapes]
