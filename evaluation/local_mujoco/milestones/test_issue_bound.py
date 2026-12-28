import unittest
import numpy as np
from issue_bound import constrain


class IssueBoundTest(unittest.TestCase):
    def test_demand_is_safe_at_issue_under_sensor_interval(self):
        rng=np.random.default_rng(349)
        q=rng.uniform(-.5,.5,(500,29))
        dq=rng.uniform(-4.,4.,q.shape)
        target=rng.uniform(-2.,2.,q.shape)
        kp=np.linspace(15.,100.,29)
        kd=np.linspace(1.,6.,29)
        cap=np.linspace(25.,88.,29)
        goal,bad=constrain(target,q,dq,-1.,1.,kp,kd,cap)
        self.assertFalse(bad.any())
        self.assertLessEqual(abs(goal).max(),1.)
        for offset in [-.01,.01]:
            for velocity in [-.5,.5]:
                tau=kp*(goal-q-offset)-kd*(dq+velocity)
                self.assertTrue((abs(tau)<=cap+1.e-10).all())
        again,_=constrain(goal,q,dq,-1.,1.,kp,kd,cap)
        np.testing.assert_array_equal(again,goal)

    def test_infeasible_and_neutral(self):
        issued,bad=constrain(np.array([.2,-.1,.32]),np.array([3.,-3.,0.]),
                              np.zeros(3),-1.,1.,10.,1.,8.)
        np.testing.assert_array_equal(bad,[True,True,False])
        np.testing.assert_array_equal(issued,[1.,-1.,.32])

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            constrain(.3,0.,0.,-1.,1.,0.,1.,8.)
        with self.assertRaises(ValueError):
            constrain(.3,0.,0.,-1.,1.,100.,10.,6.)
