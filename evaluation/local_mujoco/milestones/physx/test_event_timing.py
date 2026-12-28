import unittest

import numpy as np

from event_timing import leg_events, trace_delta, is_previous_target, stair_events


class RewardClockTest(unittest.TestCase):
    def test_stop_at_termination(self):
        x=np.array([[1.,2.],[3.,4.],[5.,6.]])
        done=np.array([[False,False],[True,False],[False,False]])
        out=trace_delta(x,done,1.)
        np.testing.assert_allclose(out[:,0],[1+3*.95,3.,5.])
        np.testing.assert_allclose(out[:,1],[2+.95*(4+.95*6),4+.95*6,6.])

    def test_one_leg_needs_twenty_contact_free_ticks(self):
        live=np.ones((28,1),bool)
        touch=np.zeros((28,1,2),bool)
        reset=np.zeros((7,1),bool)
        touch[[0,20,21,24],0,0]=True
        touch[[0,21,24],0,1]=True
        reset[6,0]=True
        out=leg_events(live,~live,reset,touch)
        self.assertEqual(np.flatnonzero(out[:,0,0]).tolist(),[0,24])
        self.assertEqual(np.flatnonzero(out[:,0,1]).tolist(),[0,21,24])

    def test_delay_endpoints(self):
        delay=np.tile([0,1,2,3,4],(4,1))
        m=is_previous_target({'delay':delay[...,None]},np.ones_like(delay,bool))
        np.testing.assert_array_equal(m.sum(0),np.arange(5))

    def test_flag_switched_feet(self):
        names=[f'iic_tread_{i}'for i in range(1,11)]
        live=np.ones((8,2),bool)
        loads=np.zeros((8,2,10,2))
        loads[:,0,0,0]=35.
        loads[:4,1,0,0]=35.
        loads[4:,1,0,1]=35.
        reset=np.array([[1,1],[0,0]],bool)
        z={'load':loads,'weight':np.full((8,2),100.),'progress':np.zeros((8,2),int),
           'dwell':np.repeat(np.arange(8)[:,None],2,1)}
        passed,alt=stair_events(z,{'terrain':[(names,[])]},live,~live,reset)
        self.assertEqual(passed.sum(),2)
        self.assertEqual(alt[-1].tolist(),[False,True])
        z['dwell'][6,0]=5
        with self.assertRaises(AssertionError):
            stair_events(z,{'terrain':[(names,[])]},live,~live,reset)
