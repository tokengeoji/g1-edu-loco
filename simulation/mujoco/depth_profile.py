# Author: Codex (IIC)
"""Published D435i geometry and the usable depth window chosen for stair trials."""
import numpy as np


# D400-series datasheet, D435/D435i optical parameters. These are nominal;
# the physical robot's intrinsics and depth scale come from its active SDK profile.
DEPTH_HFOV_DEG, DEPTH_VFOV_DEG = 87.0, 58.0
DEPTH_VGA_HFOV_DEG, DEPTH_VGA_VFOV_DEG = 75.0, 62.0
STEREO_BASELINE_M = 0.050
# Use the manufacturer's ideal operating range as the lab's usable axial window.
CAMERA_RANGE_M = (0.30, 3.00)
DEPTH_UNIT_M = 0.001  # Project's uint16 millimetre transport convention.


def quantize_depth_m(depth):
    """Round axial metres to the resolution of the published stream; preserve NaNs."""
    return (np.rint(np.asarray(depth, dtype=np.float64) / DEPTH_UNIT_M) * DEPTH_UNIT_M).astype(np.float32)
