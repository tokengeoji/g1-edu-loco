# Author: Codex (IIC)
import numpy as np

from simulation.isaaclab.stair_command import OBSERVED_SWING_EVAL
from simulation.isaaclab.stair_entry_swing_foot import observed_swing
from simulation.isaaclab.stair_random_command import MODES


def test_selects_either_advancing_airborne_foot_with_stance_behind_lip():
    lead = np.array([-.055, -.08])
    height = np.array([.002, .027])
    previous = np.array([.038, -.038])
    assert observed_swing(lead, height, previous) == 1
    assert observed_swing(lead[::-1], height[::-1], previous[::-1]) == 0


def test_preserves_legacy_guard_for_ambiguous_or_risky_observations():
    for lead, height, previous in [
        ([-.055,-.08], [.002,.004], [.038,-.038]),
        ([-.020,-.08], [.002,.027], [.080,-.080]),
        ([-.055,-.08], [.002,.027], [.025,-.025]),
        ([-.055,-.20], [.002,.027], [.170,-.170]),
    ]:
        assert observed_swing(np.array(lead), np.array(height), np.array(previous)) is None
    assert OBSERVED_SWING_EVAL not in MODES
