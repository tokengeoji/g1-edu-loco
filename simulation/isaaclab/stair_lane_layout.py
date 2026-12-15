# Author: Codex (IIC)
"""World coordinates for isolated physical courses and their matching render copies."""
import os


def lane_layout():
    mode = os.environ.get("G1_STAIR_LANE_LAYOUT", "legacy")
    if mode not in ("legacy", "centered", "compact-yz-v1"):
        raise ValueError(f"Unsupported G1_STAIR_LANE_LAYOUT {mode!r}")
    return mode


def lane_center_y(index, mode):
    if type(index) is not int or index < 0:
        raise ValueError("The course slot must be a nonnegative integer")
    if mode == "legacy":
        return 8. * index
    if mode == "compact-yz-v1":
        index %= 15
    elif mode != "centered":
        raise ValueError(f"Unknown stair lane layout {mode!r}")
    # Keep the same physical spacing, reducing the largest world coordinate by half.
    # At 75 lanes the release torso lies within 296 m, away from the 512 m binade transition.
    position = (index + 1) // 2
    return 8. * (position if index % 2 else -position)


def lane_elevation(index, mode):
    """Separate rows vertically by 8 m while preserving the direction of gravity."""
    if type(index) is not int or index < 0:
        raise ValueError("The course slot must be a nonnegative integer")
    if mode == "compact-yz-v1":
        return lane_center_y(index // 15, "centered")
    if mode in ("legacy", "centered"):
        return 0.
    raise ValueError(f"Unknown stair lane layout {mode!r}")


def render_offsets(reference_y, physical_count, copy_index, render_y):
    """Offsets from the physical shelf to matching indexed render-only shelves."""
    import torch
    layout = lane_layout()
    z = [lane_elevation(copy_index * physical_count + i, layout) - lane_elevation(i, layout)
         for i in range(physical_count)]
    return torch.stack((reference_y.new_tensor(render_y) - reference_y, reference_y.new_tensor(z)), dim=1)


def recorded_lane_y(lane):
    """Old receipts predate explicit world coordinates and used positive 8 m spacing."""
    return float(lane.get("lane_world_y_m", 8. * lane["slot"]))
