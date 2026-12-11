# Author: Codex (IIC)
"""Inspect enabled terrain-contact bodies and measure upward normal support."""
from collections import defaultdict

import numpy as np
from pxr import Usd, UsdPhysics


FOOT_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
# Ankle pitch shells can scrape a riser. They are in the foot assembly,
# and only the ankle roll/sole links get ordered tread and landing credit.
FOOT_ASSEMBLY_NAMES = (*FOOT_NAMES, "left_ankle_pitch_link", "right_ankle_pitch_link")


def terrain_collision_inventory(stage, robot_path, body_names=None):
    """Map each collision-bearing rigid link to its enabled USD collider paths."""
    root = stage.GetPrimAtPath(robot_path)
    if not root.IsValid():
        raise RuntimeError(f"Cannot inventory terrain collisions without robot prim {robot_path}")
    colliders = defaultdict(list)
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if (not prim.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
            continue
        body = prim
        while body != root and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if body.GetParent() != root or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Enabled robot collider has no direct rigid link: {prim.GetPath()}")
        name = body.GetName()
        if body_names is not None and name not in body_names:
            raise RuntimeError(f"Enabled terrain collider missing from PhysX articulation: {prim.GetPath()}")
        colliders[name].append(str(prim.GetPath().MakeRelativePath(root.GetPath())))
    missing = set(FOOT_NAMES) - colliders.keys()
    if missing:
        raise RuntimeError(f"No enabled USD sole collision on {sorted(missing)}")
    return {name: tuple(sorted(paths)) for name, paths in sorted(colliders.items())}


def terrain_contact_links(inventory):
    """Order the two existing sole sensors first, followed by non-foot links."""
    return (*FOOT_NAMES, *(name for name in inventory if name not in FOOT_ASSEMBLY_NAMES))


def upward_normal_load(normal_force, world_normal_z):
    """Sum only upward components from individual terrain contact points."""
    if not np.isfinite(normal_force).all() or not np.isfinite(world_normal_z).all():
        raise ValueError("Nonfinite normal force or direction in terrain contacts")
    return float(np.dot(np.maximum(normal_force, 0.), np.maximum(world_normal_z, 0.)))


def torso_forward_projection(quat):
    """World +x component of the body's forward axis for a wxyz quaternion."""
    return 1. - 2. * quat[..., 2:].square().sum(dim=-1)


def check_contact_view(view, sensor_paths, surface_count):
    if (view.sensor_count, view.filter_count) != (len(sensor_paths), surface_count):
        raise RuntimeError("Unexpected PhysX body/surface contact view size")
    if tuple(str(path) for path in view.sensor_paths) != tuple(sensor_paths):
        raise RuntimeError("Unexpected PhysX rigid terrain contact sensor order")


def check_contact_buffer(counts, starts, capacity):
    populated = counts > 0
    if (int(counts.sum()) >= capacity
            or np.any(populated & ((starts < 0) | (starts + counts > capacity)))):
        raise RuntimeError("PhysX terrain contact buffer saturated or misindexed")
