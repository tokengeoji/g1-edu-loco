# Author: Codex (IIC)
"""Numerical training-only cost checks for calibrated toe/heel spheres and command tracking."""
import unittest

import numpy as np
from simulation.isaaclab.stair_course import Course
from simulation.isaaclab.stair_dense_signals import CLEARANCE, SPEED, DenseSignal, body_heading_velocity, edge_table


class DenseSignals(unittest.TestCase):
    def setUp(self):
        # Forefoot and heel rows include lateral offsets so one swing cannot earn duplicate costs.
        xyz = [[-.05,-.025,-.03],[-.05,.025,-.03],[.12,-.03,-.03],[.12,.03,-.03],[.14,0.,-.028]]
        self.spheres = np.tile(np.c_[xyz,np.full(5,.005)],(2,1,1))

    def cost(self, kind, x, dx, z, load=0., command=.5, roll=0.):
        course=Course(kind,.05,going_m=.26)
        signal=DenseSignal(CLEARANCE,edge_table([course]),self.spheres)
        pose=np.zeros((1,2,7))
        pose[...,0]=x
        pose[...,2]=z
        pose[...,3]=np.cos(roll/2)
        pose[...,4]=np.sin(roll/2)
        after=pose.copy()
        after[:,0,0]+=dx
        return signal.costs(pose,after,np.array([[load, 300.]]),np.array([30.]),np.array([0.]),
                            np.array([[command,0.,0.]]))[0]

    def test_ascent_forefoot_and_descent_trailing_heel(self):
        self.assertAlmostEqual(self.cost("up",.68,.01,.035),-.005)
        self.assertAlmostEqual(self.cost("down",.88,.01,.21),-.005)
        self.assertEqual(self.cost("up",.68,.01,.2),0.)
        self.assertEqual(self.cost("down",.68,.01,.21),0.)
        self.assertEqual(self.cost("down",.88,.01,.5),0.)
        self.assertEqual(self.cost("up",.68,.01,.035,load=30.),0.)
        # A foot already swinging into the edge is still moving when the operator asks for a hold.
        self.assertAlmostEqual(self.cost("up",.68,.01,.035,command=0.),-.005)

    def test_no_positive_reward_for_in_place_height_or_backward_motion(self):
        self.assertEqual(self.cost("up",.68,0.,1.),0.)
        self.assertEqual(self.cost("up",.68,-.01,.035),0.)
        self.assertLessEqual(self.cost("up",.68,.01,.05,roll=.5),0.)

    def test_dense_speed_tracks_delivered_forward_and_stop(self):
        velocities=np.array([0.,.5,1.,-.5,0.,.50])
        commands=np.array([[v,0.,0.] for v in [.5,.5,.5,.5,0.,0.]])
        commands[0,1:]=[.1,.07]
        rotated=body_heading_velocity(np.array([[2**-.5,0,0,2**-.5]]),np.array([[0.,.4,.3]]))
        self.assertAlmostEqual(rotated.item(),.4)
        costs=DenseSignal(SPEED).costs(None,None,None,None,velocities,commands)
        np.testing.assert_allclose(costs,[-.0002,0.,-.0002,-.0002,0.,-.0002],atol=1e-12)
