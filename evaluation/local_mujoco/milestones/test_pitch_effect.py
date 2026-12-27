import unittest
import numpy as np

from pitch_effect import impact


class MatchedPitch(unittest.TestCase):
    @staticmethod
    def arrays():
        row = {k:np.zeros((12,29)) for k in ('q','dq','tau')}
        row.update(load=np.zeros(12), hit=None, limit=50., bounds=np.zeros((6,29)))
        row.update({k:np.zeros((3,29)) for k in ('raw','target','action')})
        return row

    def test_history_before_first_distinct_pd_command(self):
        a,b = self.arrays(),self.arrays()
        b['raw'][1,26] = b['action'][1,26] = .01
        b['target'][2] = .01
        b['tau'][8] = 3
        r=impact(a,b)
        self.assertTrue(r['same_first_command'])
        self.assertEqual(r['applied_lag_ms'],20)
        self.assertEqual(r['peak_torque_delta'],0.)
        self.assertEqual(r['axes_at_delayed_change'],29)

    def test_identical(self):
        a,b = self.arrays(),self.arrays()
        self.assertFalse(impact(a,b)['control_change'])
        a['load'][5] = .35
        with self.assertRaises(AssertionError):
            impact(a,b)

    def test_other_input_first_is_not_a_valid_pair(self):
        a,b = self.arrays(),self.arrays()
        b['action'][1,10] = b['raw'][1,26] = b['target'][1,26] = .1
        with self.assertRaises(ValueError):
            impact(a,b)
