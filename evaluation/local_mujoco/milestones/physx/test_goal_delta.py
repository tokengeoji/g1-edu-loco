import unittest
import numpy as np

from goal_delta import check,summary
from predict_demand import fit,score


class SlewTest(unittest.TestCase):
    def test_limit_carries_across_decisions(self):
        positions=np.array([[0.],[1.],[1.],[.3],[.1]])
        delta,changed=check(positions,[20.],[True]*5)
        np.testing.assert_allclose(delta[:,0],[2.5,0.,1.75,.5])
        np.testing.assert_allclose(changed[:,0],[.6,.2,.1,0.],atol=1.e-12)
        x=summary([(delta,changed)],['hip'])
        self.assertEqual(x['replay_changed']['commands'],3)
        self.assertEqual(x['above_slope']['commands'],2)
        self.assertEqual(summary([],['hip'])['episodes'],0)

    def test_estimate_uses_one_normalized_coefficient(self):
        p=np.array([[0.,4.],[0.,2.]])
        x=np.array([[2.,-1.],[4.,1.]])
        coef=fit(p,x,p+.25*x,np.array([3.,10.]))
        self.assertAlmostEqual(coef,.25)
        out=score({'test':p},p+.25*x,np.array([.1,.1]),np.array([.9,3.9]))
        self.assertEqual(out['test']['hits'],0)
        self.assertEqual(out['test']['wrong'],1)
        self.assertEqual(out['test']['missed'],1)
