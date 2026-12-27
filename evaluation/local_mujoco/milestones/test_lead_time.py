import unittest
from collections import Counter
import numpy as np

from lead_time import LEAD_MS, evaluate, warning


class LeadTime(unittest.TestCase):
    def test_lookahead_does_not_read_violation(self):
        q = np.zeros(12)
        q[10:] = [-1.1, -1.2]
        v = np.zeros_like(q)
        q[3] = -.92
        v[3] = -2.
        q[7] = -.95
        v[7] = -2.
        counters = {str(ms):Counter() for ms in LEAD_MS}
        evaluate(q,v,-1.,1.,False,counters)
        self.assertEqual(counters['18']['last'],1)
        self.assertEqual(counters['18']['one_cycle_before'],0)
        self.assertEqual(counters['30']['one_cycle_before'],1)
        self.assertEqual(counters['30']['prior_new'],1)
        self.assertEqual(counters['30']['episodes_with_breach'],1)

    def test_clean_denominator(self):
        q = np.zeros(12)
        v = np.zeros_like(q)
        q[3]=.92
        v[3]=2.
        counters={str(ms):Counter() for ms in LEAD_MS}
        evaluate(q,v,-1.,1.,True,counters)
        self.assertEqual(counters['18']['added_alerts'],0)
        self.assertEqual(counters['30']['added_alerts'],1)
        self.assertEqual(counters['30']['clean_affected'],1)
        self.assertEqual(counters['30']['clean_observations'],len(range(4,len(q),4)))

    def test_sides(self):
        q=np.array([.95,-.95,0.])
        np.testing.assert_array_equal(warning(q,np.array([2.,-2.,.1]),-1.,1.,18),[1,-1,0])
