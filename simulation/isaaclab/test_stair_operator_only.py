"""The operator is downstream of the unmodified entry decision and cannot change its state."""
from types import SimpleNamespace
import unittest
import numpy as np
from simulation.isaaclab.stair_command import OPERATOR_ONLY_EVAL
from simulation.isaaclab.stair_entry_operator_only import OrdinalWaypointCommands, WaypointOperator
from simulation.isaaclab.stair_entry_readiness import Edge
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_entry_readiness_v4 import DWELL_TICKS, WAYPOINTS
from simulation.isaaclab.stair_random_command import ORDINAL_ENTRY, RandomSpeedSchedule
from simulation.isaaclab.stair_vector_collect import _command_horizon
from simulation.isaaclab.test_stair_entry_readiness import CAMERA


class DownstreamOperatorTest(unittest.TestCase):
    def setUp(self):
        spec=dict(mode=OPERATOR_ONLY_EVAL,seed=31001,rollout=0)
        self.source=OrdinalWaypointCommands(1,CAMERA,spec)
        self.operator=self.source.operator
        self.gate=self.source.gate
        self.feet=np.array([[[.02,.09,-.77,1.,0.,0.,0.],[.02,-.09,-.77,1.,0.,0.,0.]]])
        self.gravity=np.array([[0.,0.,-1.]])
        self.angular=np.zeros((1,3))

    def test_same_v3_and_random_speed_prefix(self):
        self.assertIs(type(self.gate),OrdinalStairEntryReadiness)
        legacy=RandomSpeedSchedule(1,31001,0)
        for tick in range(0,2950,10):
            np.testing.assert_array_equal(self.source.schedule.requested(tick),legacy.requested(tick))
        self.assertGreaterEqual(self.source.schedule.requested(9000)[0,0],.25)
        cs=[SimpleNamespace(kind=k,horizon_s=h,pre_waypoint_horizon_s=None) for k,h in [('up',12.),('continuous',24.)]]
        self.assertEqual(_command_horizon(cs,self.source.spec),1500)
        self.assertEqual([c.horizon_s for c in cs],[18.,30.])
        self.assertEqual(_command_horizon(cs,{'mode':ORDINAL_ENTRY}),1200)

    def test_operator_zero_and_braking_preserve_gate_result_and_state(self):
        self.gate.phase[0]='traverse'
        self.gate.last[0]={'reason':'first_transfer_observed','phase':'traverse'}
        self.operator.origin[0]=0.
        self.gate.valid_frame[0]=True
        cmd=np.array([[.4,-.1,.08]],dtype=np.float32)
        old=cmd.copy(); prev=dict(self.gate.last[0])
        def step(t):
            self.gate.frame_tick=t
            out=self.operator.apply(t,self.gate,cmd,self.feet,self.gravity,self.angular)
            np.testing.assert_array_equal(cmd,old)
            self.assertEqual(self.gate.last[0],prev)
            return out[0]
        self.operator.odometry[0].distance=WAYPOINTS[0]-.1
        out=step(0)
        self.assertAlmostEqual(out[0],.15,places=6)
        np.testing.assert_array_equal(out[1:],cmd[0,1:])
        self.operator.odometry[0].distance=WAYPOINTS[0]+.001
        self.gate.edge[0]=Edge(.60,0.,0.,-.10,-.85)
        self.gate.tread_depth[0]=.275
        for t in range(10,DWELL_TICKS+20,10):
            np.testing.assert_array_equal(step(t),np.zeros(3))
        np.testing.assert_array_equal(step(DWELL_TICKS+20),old[0])
        self.operator.odometry[0].distance=WAYPOINTS[1]+.001
        for t in range(DWELL_TICKS+30,DWELL_TICKS+1500,10):
            np.testing.assert_array_equal(step(t),np.zeros(3))
        self.assertEqual(self.operator.waypoint[0],1)

if __name__=='__main__':
    unittest.main()
