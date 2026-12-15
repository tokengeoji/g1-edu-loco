# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_stride_audit import (assign_side, has_unloaded_swing,
    lane_motion, pair, side_events, validate_commands)


def sample(sides, drift=0., roll_end=0.):
    dirs=np.r_[np.full(500,-1), np.repeat(sides,50)]
    n=len(dirs)
    ticks=np.arange(1,n+1)
    phase=np.maximum(ticks-500,0)/100
    theta=np.deg2rad(np.sin(2*np.pi*phase)*5+phase*roll_end)
    torso=np.zeros((n,7))
    torso[:,3],torso[:,4]=np.cos(theta/2),np.sin(theta/2)
    torso[:,1]=40+np.sin(2*np.pi*phase)*.025+phase*drift
    torso[:,0]=phase*.28
    foot=np.zeros((n,2,7))
    foot[...,3]=1
    loads=np.zeros((n,2,1,3))
    loads[dirs<0,:,0,1]=70
    for i in (0,1):
        loads[dirs==i,i,0,1]=140
    return lane_motion(ticks,torso,foot,loads,38.,40.)


class TestStride(unittest.TestCase):
    def test_no_change_for_double_support_and_chatter(self):
        speeds=np.zeros((240,2))
        load=np.repeat([[60.,65.]],len(speeds),axis=0)
        load[12:20]=[100.,5.]
        load[40:70]=[5.,100.]
        load[120:160]=[10.,95.]
        load[175:215]=[100.,10.]
        speeds[175:215,0]=100*.21
        self.assertEqual(side_events(assign_side(load,speeds,38)),[(1,59)])

    def test_phased_oscillation_has_no_same_side_residual(self):
        row,cycles,halves,windows=sample([0,1,0,1,0,1,0])
        self.assertEqual((row['full_cycles'],len(halves)),(3,6))
        self.assertEqual(row['bilateral_unloaded_cycles'],3)
        self.assertLess(row['median_cycle_y_abs_residual_m'],1e-9)
        self.assertLess(row['median_cycle_roll_abs_residual_deg'],1e-9)
        self.assertAlmostEqual(row['median_cycle_roll_amplitude_deg'],10.)
        self.assertAlmostEqual(row['median_cycle_y_amplitude_m'],.05)
        self.assertEqual((row['growth_eligible_windows'],cycles[0]['anchor']),(1,'L'))
        self.assertAlmostEqual(windows[0]['roll_amplitude_slope_deg_per_cycle'],0.)

    def test_same_side_drift_and_support_phase_alignment(self):
        row,cs,_,_=sample([1,0,1,0,1,0,1],drift=-.013,roll_end=1.7)
        self.assertAlmostEqual(row['median_cycle_signed_y_residual_m'],-.013)
        self.assertAlmostEqual(row['median_cycle_signed_roll_residual_deg'],1.7)
        self.assertTrue(all(c['anchor']=='R' for c in cs))
        self.assertAlmostEqual(row['median_cycle_forward_m'],.28)

    def test_censoring(self):
        row,cycles,_,windows=sample([0,1])
        self.assertEqual(row['full_cycles'],0)
        self.assertEqual(windows[0]['unmatched_half_cycle'],1)
        self.assertIsNone(windows[0]['roll_amplitude_slope_deg_per_cycle'])
        self.assertIsNone(row['median_cycle_y_abs_residual_m'])
        self.assertFalse(has_unloaded_swing(np.r_[np.zeros(19),80.,np.zeros(19)],38))

    def test_immediate_hardware_rejection_censored(self):
        row,cs,hs,ws=lane_motion(np.arange(0),np.zeros((0,7)),np.zeros((0,2,7)),np.zeros((0,2,1,3)),38.,0.)
        self.assertEqual((row["last_tick"],row["full_cycles"],cs,hs,ws),(0,0,[],[],[]))
        self.assertIsNone(row["terminal_lane_offset_m"])

    def test_reject_command_leak(self):
        ticks=np.arange(55)*10
        cmds=np.zeros((55,2,3))
        cmds[50:,:,0]=.5
        raw=dict(policy_physics_tick=ticks,command=cmds,policy_active=np.ones((55,2),bool))
        self.assertEqual(validate_commands(raw,[{},{}]),110)
        cmds[53,1,0]=0
        with self.assertRaisesRegex(ValueError,'external clock'):
            validate_commands(raw,[{},{}])

    def test_reject_mismatched_reset(self):
        a=dict(actor='student',case_id='a',initial_state_sha256='a')
        b=dict(a,actor='official-zero',initial_state_sha256='b')
        with self.assertRaisesRegex(ValueError,'initial state'):
            pair([a,b])


if __name__=='__main__':
    unittest.main()
