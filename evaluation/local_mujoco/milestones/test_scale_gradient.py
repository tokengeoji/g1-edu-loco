import unittest
import numpy as np

from scale_gradient import decompose


class TestScale(unittest.TestCase):
    def test_nonzero_history_and_minibatch_weights(self):
        rng = np.random.default_rng(516)
        g = rng.normal(0.,.01,(40,29))
        m = [rng.normal(0,.005,29).astype('f')]
        v = [np.full(29,.0001,dtype='f')]
        for grad in g:
            m.append((.9*m[-1] + .1*(grad-.006)).astype('f'))
            v.append((.999*v[-1] + .001*(grad-.006)**2).astype('f'))
        a,b,c = decompose(np.array(m[::20],float),np.array(v[::20],float),np.array([20,20]))
        ref = np.average(g.reshape(2,20,29),axis=1,weights=.9**np.arange(19,-1,-1))
        np.testing.assert_allclose(a,ref-.006,atol=1.e-7)
        np.testing.assert_allclose(b,ref,atol=1.e-7)
        self.assertTrue((c<.5).all())

    def test_ambiguous_clip_and_step_count(self):
        m = np.zeros((2,29))
        v = m.copy()
        v[1,0] = .001*.999**19
        with self.assertRaises(ValueError):
            decompose(m,v,np.array([20]))
        with self.assertRaises(ValueError):
            decompose(m,m,np.array([19]))
