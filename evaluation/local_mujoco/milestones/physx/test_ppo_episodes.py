"""Boundary cases for strict, full-rate scoring of a native PPO sample."""
import unittest
import numpy as np
from ppo_episodes import judge_episode, pitch_overlap, summarize


class TestEpisodes(unittest.TestCase):
    def setUp(self):
        n = 121
        self.hardware = dict(position_trip_urdf_bounds_rad=[[-2.,2.]],position_lower_rad=[-1.],
                             position_upper_rad=[1.],max_speed_rad_s=[10.],max_motor_torque_nm=[4.],
                             order_physx=['a'])
        self.meta = dict(directions=['up'],lanes_y=[8.],lanes_z=[0.],usd={})
        self.data = dict(weight=np.full((n,1),100.),active=np.ones((n,1),bool),other={0:[]},
                         floor=np.zeros((n,1),bool),pitch=np.zeros((n,1,2),bool),
                         torso_pose=np.zeros((n,1,7)),foot_pose=np.zeros((n,1,2,7)),
                         torso_vel=np.ones((n,1,6)),vertical=np.zeros((n,1,11,2)),
                         landing=np.zeros((n,1,2)))
        for key in ('q','dq','torque'):
            self.data[key] = np.zeros((n,1,1))
        body = self.data['torso_pose']
        body[:,0,:4] = [1.,8.,.8,1.]
        body[80:,0,0] = np.linspace(3.90,4.90,41)
        self.data['foot_pose'][...,1] = 8.
        for i in range(10):
            self.data['vertical'][8*i:8*i+8,0,i,i%2] = 35.
        self.data['vertical'][80:,0,10,0] = 35.
        self.data['vertical'][90:98,0,10,1] = 35.
        self.data['landing'] = self.data['vertical'][:,:,10]

    def score(self,reason=5):
        return judge_episode(self.data,self.meta,self.hardware,0,0,121,reason)

    def test_crossing(self):
        self.assertTrue(self.score()['safe'])
        self.data['vertical'][4:8,0,0] = [0.,35.]
        self.assertFalse(self.score()['safe'])

    def test_landing(self):
        self.data['vertical'][97,0,10,1] = 34.
        self.assertFalse(self.score()['safe'])

    def test_last_tick(self):
        self.data['q'][-1,0,0] = 1.001
        self.assertFalse(self.score()['safe'])
        self.data['q'][:] = 0.
        self.data['other'][0].append((121,'knee'))
        self.assertFalse(self.score()['safe'])

    def test_pitch(self):
        geometry = dict(usd={},samples=np.zeros((2,26,3)),
                        up=dict(bounds=[0.,6.4,.65],edges=[1.,6.4],heights=[0.,.18]))
        pose = self.data['foot_pose']
        pose[...,3] = 1.
        pose[...,2] = .1
        pose[-1,0,0,0] = 1.
        self.data['pitch'] = pitch_overlap(geometry,self.meta,pose)
        self.assertEqual(self.data['pitch'].sum(),1)
        self.assertFalse(self.score()['safe'])

    def test_censor(self):
        s = summarize([self.score(0),self.score(2),self.score()])
        self.assertEqual((s['censored'],s['closed']['n'],s['closed']['safe']),(1,2,1))


if __name__=='__main__':
    unittest.main()
