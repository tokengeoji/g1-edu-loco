# Author: Codex (IIC)
"""World coordinates for isolated physical courses and their matching render copies."""
import os


def lane_layout():
    mode = os.environ.get("G1_STAIR_LANE_LAYOUT", "legacy")
    if mode not in ("legacy", "centered"):
        raise ValueError(f"Unsupported G1_STAIR_LANE_LAYOUT {mode!r}")
    return mode


def lane_center_y(index, mode):
    if type(index) is not int or index < 0:
        raise ValueError("The course slot must be a nonnegative integer")
    if mode == "legacy":
        return 8. * index
    if mode != "centered":
        raise ValueError(f"Unknown stair lane layout {mode!r}")
    # Keep the same physical spacing, reducing the largest world coordinate by half.
    # At 75 lanes the release torso lies within 296 m, away from the 512 m binade transition.
    position = (index + 1) // 2
    return 8. * (position if index % 2 else -position)


def recorded_lane_y(lane):
    """Old receipts predate explicit world coordinates and used positive 8 m spacing."""
    return float(lane.get("lane_world_y_m", 8. * lane["slot"]))
