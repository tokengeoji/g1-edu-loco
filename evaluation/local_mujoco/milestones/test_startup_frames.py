import unittest
from startup_frames import FirstThree


class FirstThreeTest(unittest.TestCase):
    def test_duplicate_then_distinct(self):
        estimator=FirstThree()
        estimator.update(0.,.9,0.)
        estimator.update(0.,.9,0.)
        estimator.update(.02,.62,0.)
        self.assertAlmostEqual(estimator.update(.04,.6,0.),.62)
        self.assertAlmostEqual(estimator.update(1.,.8,.5),.62)
        self.assertEqual(len(estimator.samples),3)

    def test_frame_integrity(self):
        estimator=FirstThree()
        estimator.update(.02,.6,0.)
        for args in [(0.,.6,0.),(.04,.6,.5),(.04,1.1,0.),(.04,float('nan'),0.)]:
            with self.assertRaises(ValueError):
                estimator.update(*args)
