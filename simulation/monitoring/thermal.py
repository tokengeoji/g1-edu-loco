# Author: Codex (IIC)
"""Use the PC2 motor temperature classifier on recorded readings."""

import ctypes
import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _classifier():
    path = Path(__file__).resolve().parents[1] / "vendor" / "libg1_temperature.so"
    try:
        classifier = ctypes.CDLL(str(path)).g1_motor_temperature_level
    except OSError as exc:
        raise RuntimeError(f"Cannot load the motor temperature classifier at {path}: {exc}") from exc
    classifier.argtypes = (ctypes.c_double, ctypes.c_double)
    classifier.restype = ctypes.c_char_p
    return classifier


def motor_level(casing, winding):
    """Classify the available finite readings, or return None when both are missing."""
    readings = [v for v in (casing, winding)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    if not readings:
        return None
    return _classifier()(max(readings), min(readings)).decode("ascii")
