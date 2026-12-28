import unittest
import numpy as np
from ppo_delay import cycle, rates


class CommandTiming(unittest.TestCase):
    def test_holds_and_history(self):
        lag=np.array([[0,0],[4,0],[0,4],[3,3],[4,1]])
        ages=4*np.arange(5)[:,None]+np.zeros_like(lag)
        mask,dur=cycle(ages,np.zeros_like(lag),np.ones((20,2),bool),lag,np.ones_like(lag))
        np.testing.assert_array_equal(mask[:,0],[False,True,True,True,False])
        np.testing.assert_array_equal(dur[mask],[0,8,7,3,5,2])

    def test_excludes_cuts_and_resets(self):
        lag=np.zeros((6,1),int)
        age=np.array([24,28,0,4,8,12])[:,None]
        reason=np.array([0,5,0,0,0,0])[:,None]
        valid=np.ones((24,1),bool)
        cmd=np.array([.5,.5,0.,0.,.5,.5])[:,None]
        mask,_=cycle(age,reason,valid,lag,cmd)
        self.assertEqual(np.flatnonzero(mask).tolist(),[4])
        lag[1]=5
        with self.assertRaises(AssertionError):
            cycle(age,reason,valid,lag,cmd)

    def test_limits_are_axis_specific_and_strict(self):
        req=np.array([[8.,-6.],[9.,-5.]])
        pred=np.array([[8.,-5.5],[7.7,-5.]])
        out=rates(np.ones(2,bool),req,pred,np.array([1.,1.]),np.array([8.,5.]))
        self.assertEqual(out['actual_axis_ticks'],2)
        self.assertEqual(out['actual_commands'],2)
        self.assertEqual(out['estimate'],dict(hit=1,miss=1,false_alarm=0))
        self.assertEqual(out['possible_if_current'],dict(hit=2,miss=0,false_alarm=2))
        self.assertEqual(out['certain_if_current'],dict(hit=0,miss=2,false_alarm=0))
        self.assertEqual(out['exceeds_sensor_bound'],1)
