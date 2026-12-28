import unittest

import numpy as np

import ankle_horizon as ah


class AnkleHorizonTest(unittest.TestCase):

    def test_forecast_uses_seconds(self):
        x=np.zeros((2,2,3))
        x[...,0]=-.04
        q=np.full((2,2),.1)
        y=ah.predict(x,q,np.zeros((4,3)))
        np.testing.assert_allclose(y['linear'][1,1],[.09,.08,.07,.06])
        np.testing.assert_allclose(y['current'],.1)
        np.testing.assert_allclose(y['learned'],.1)

    def test_detects_only_correct_end_and_time(self):
        # Rows represent onset, ongoing crossing, inactive tail and wrong side.
        x=np.zeros((4,1,3))
        q=np.array([[.95],[1.1],[-.5],[.99]])
        before=q.copy()
        x[0,:,0]=.2
        truth=np.array([[.97,1.03,1.04,1.02],[1.1,1.07,1.,.99],
                        [-.5,-.4,-1.2,-1.2],[0.,-1.03,-.9,-.7]])[:,None,:]
        active=np.ones((4,4),bool)
        active[2,-2:]=False
        z=dict(x=x,q=q,before=before,truth=truth,lo=np.array([-1.]),hi=np.array([1.]),active=active)
        r=ah.assess(z,slice(None),np.zeros((4,3)))
        self.assertEqual(r['linear']['crossed'],2)
        self.assertEqual(r['linear']['samples'],10)
        self.assertEqual(r['linear']['warning'],dict(hits=1,miss=1,extra=1))
        self.assertEqual(r['current']['exact'],dict(hits=0,miss=2,extra=0))
        r=ah.assess(z,slice(None),np.zeros((4,3)),include_ongoing=True)
        self.assertEqual(r['linear']['crossed'],3)
        self.assertEqual(r['linear']['samples'],14)

    def test_fit_ignores_reset_targets(self):
        rng=np.random.default_rng(71)
        x=rng.normal(size=(11,2,3))
        q=rng.normal(size=(11,2))
        coeff=rng.normal(size=(4,3))
        truth=q[...,None]+x@coeff.T
        truth[:2,:,2:]=999.
        active=np.ones((11,4),bool)
        active[:2,2:]=False
        result=ah.fit([dict(active=active,truth=truth,q=q,x=x)],slice(None))
        np.testing.assert_allclose(result,coeff,atol=1e-13)

    def test_remap_clip_and_units(self):
        names=[s+'_ankle_'+k+'_joint' for k in ('pitch','roll') for s in ('left','right')]
        h=dict(actor_indices=[0,2,1,3],order_physx=[names[i]for i in (0,2,1,3)],
               actor_to_physx_sign=[1]*4,q_default_rad=[0]*4,
               action_scale_rad=[.5]*4,position_lower_rad=[-1]*4,position_upper_rad=[1]*4)
        x,q,_,_=ah.signals(np.tile([.2,.1,-3.,5.],(2,4,1)),h)
        np.testing.assert_allclose(x[0,1],[.04,-1.2,.8])
        np.testing.assert_allclose(q,.2)
        h['actor_to_physx_sign'][1]=-1.
        with self.assertRaises(AssertionError):
            ah.signals(np.zeros((1,4,4)),h)
