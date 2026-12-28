import unittest
import numpy as np

from paired_elites import contrasts, elites


class PairedSelectionTest(unittest.TestCase):
    def test_constant_down_score_has_no_influence(self):
        a=np.arange(14,dtype=float).reshape(7,2)
        orig,scores=elites(a,np.full((7,2),7.))
        alternative,baseline=elites(a,np.zeros((7,2)))
        np.testing.assert_array_equal(orig,[6,5,4])
        np.testing.assert_array_equal(orig,alternative)
        np.testing.assert_allclose(scores-baseline,1.4)

    def test_stable_ties_and_down_difference(self):
        a=np.ones((7,2))
        b=a.copy()
        b[5,:]=0.
        b[6,:]=2.
        np.testing.assert_array_equal(elites(a,b)[0],[6,0,1])
        np.testing.assert_array_equal(elites(a,a)[0],[0,1,2])

    def test_anti_correlated_flags(self):
        a=np.array([[1,1],[0,1],[1,1]],bool)
        b=np.array([[0,1],[1,1],[0,1]],bool)
        r=contrasts(a,b,a,b)
        self.assertEqual(r['varying_both'],1)
        self.assertEqual(r['varying_joint'],0)
        self.assertEqual(r['joint'],3)
        self.assertEqual(r['disagree'],3)
