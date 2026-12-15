# Author: Codex (IIC)
"""Regression checks for historical first support and force present at the transfer decision."""
import unittest

import numpy as np

from simulation.isaaclab.stair_entry_transfer_audit import assess_claim


class TransferEvidenceTest(unittest.TestCase):
    def test_foot_previously_supported_first_tread_but_is_now_on_third(self):
        surfaces = ["iic_tread_1", "iic_tread_3"]
        loads = np.zeros((45, 2, 2, 3))
        loads[:20, 0, 0, 1] = 70.
        loads[20:, 0, 1, 1] = 72.
        loads[:, 1, 0, 1] = 71.
        ticks = np.arange(1, 46)
        early = assess_claim(loads, ticks, surfaces, 0, 20, 40.)
        late = assess_claim(loads, ticks, surfaces, 0, 45, 40.)
        other_foot = assess_claim(loads, ticks, surfaces, 1, 45, 40.)
        self.assertEqual((early["status"], late["status"], other_foot["status"]),
                         ("verified_current", "late_after_first_foot_left", "verified_current"))
        self.assertEqual(late["loaded_surfaces_at_claim"], ["iic_tread_3"])

    def test_sliding_loaded_foot_lacks_qualifying_window(self):
        loads = np.zeros((36, 2, 1, 3))
        loads[:, 0, 0, 1] = 100.
        loads[:, 0, 0, 2] = 21.  # 0.21 m/s exceeds the settled support limit
        loads[:, 1, 0, 1] = 100.
        result = assess_claim(loads, np.arange(1, 37), ["iic_tread_1"], 0, 36, 40.)
        self.assertEqual(result["status"], "unverified_same_foot")
        self.assertEqual(result["first_tread_qualified_ticks_in_trailing_window"], 0)


if __name__ == "__main__":
    unittest.main()
