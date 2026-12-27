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
