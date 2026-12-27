"""Small regression cases for the paired-score comparison."""
import unittest
import numpy as np

from paired_summary import objective, ranks, concordance
from timing import first


class PairCheck(unittest.TestCase):
    def test_minimum_precedes_aggregation(self):
        x = np.array([[100.,20.,0.,40.],[35.,20.,35.,40.]])
        y = np.array([[0.,40.,100.,20.],[35.,40.,35.,20.]])
        # The first candidate depends on which engine receives which distance.
        actual = objective(np.minimum(x,y))
        np.testing.assert_allclose(actual,[4.,46.7])
        self.assertEqual(np.argmax(actual),1)
        self.assertEqual(np.argmax(np.minimum(objective(x),objective(y))),0)

    def test_replay_order(self):
        from averaged_update import change, summarize
        meta = dict(di='UP',dist=.5,initial_y_m=.02,index=3,seed=5,speed=.5)
        ref = dict(record=meta,safe=True,score=90.)
        trial = dict(record=meta,safe=False,score=20.)
        edges = [dict(edge=12.),dict(edge=-6.)]
        same = change(ref,trial,0,edges,True)
        next_draw = change(ref,trial,1,edges,True)
        self.assertEqual((same['lead'],same['delta']),(-6.,-70.))
        self.assertEqual((next_draw['lead'],next_draw['delta']),(12.,70.))
        self.assertEqual(summarize([next_draw])['gain'],1)
        self.assertEqual(summarize([same])['loss'],1)
        with self.assertRaises(AssertionError):
            change(ref,trial,1,edges,False)
        with self.assertRaises(AssertionError):
            change(ref,dict(trial,record=dict(meta,initial_y_m=-.02)),1,edges,True)
        self.assertEqual(change(ref,ref,0,edges,False)['delta'],0.)

    def test_half_deviations(self):
        from half_displacement import halfway
        original = np.full((7,42),.2)
        original[1:4,10:20] = .3
        original[4:,10:20] = .1
        mid = halfway(original)
        self.assertEqual(mid.shape,(6,42))
        np.testing.assert_allclose(mid[:3,10:20],.25)
        np.testing.assert_allclose(mid[3:,10:20],.15)
        self.assertTrue((mid[:,20:]==original[0,20:]).all())
        original[1,20] += .001
        with self.assertRaises(AssertionError):
            halfway(original)

    def test_rank_ties(self):
        np.testing.assert_array_equal(ranks(np.array([9.,9.,4.,10.])),[1.5,1.5,0.,3.])
        self.assertIsNone(concordance(np.ones(7),np.arange(7)))
        self.assertAlmostEqual(concordance(np.arange(7),-np.arange(7)),-1.)

    def test_one_based_tick(self):
        self.assertEqual(first([False,True,True]),2)
        self.assertEqual(first([False,False]),3)
        self.assertEqual(first([True]),1)


if __name__=='__main__':
    unittest.main()
