import unittest
import torch
from heading import Heading


class HeadingTest(unittest.TestCase):
    def test_single_direction_per_lane_only(self):
        b = torch.zeros(2,768)
        b[:,23] = torch.tensor([.25,-.25])
        b[:,47] = -1.
        b[:,69] = .5
        raw = b.clone()
        p = Heading(lambda x,y:x)
        torch.testing.assert_close(p(b,None),b)
        for _ in range(5):
            y = p(b,None)
        torch.testing.assert_close(y[0,50:72:3],torch.tensor([0.,0.,0.,-.04,-.08,-.12,-.16,-.20]))
        torch.testing.assert_close(y[1,50:72:3],-y[0,50:72:3])
        torch.testing.assert_close(raw,b)
        y[:,50:72:3]=0.
        torch.testing.assert_close(y,b)
        b[0,69]=0.
        self.assertTrue((p(b,None)[0,50:72:3]==0.).all())
        b[0,69]=.5
        y=p(b,None)
        self.assertAlmostEqual(float(y[0,71]),0.)
        self.assertAlmostEqual(float(y[1,71]),.28,places=6)
        self.assertEqual(tuple(p.take(8).shape),(16,2))

    def test_tilted_gyro_and_clipping(self):
        b = torch.zeros(1,768)
        b[:,45:48] = torch.tensor([0.,-.6,-.8])
        b[:,21:24] = torch.tensor([-5.,.15,.20])
        b[:,69] = .5
        p = Heading(lambda x,y:x)
        for _ in range(31):
            y = p(b,None)
        self.assertAlmostEqual(float(y[0,71]),-1.)
        self.assertAlmostEqual(float(p.yaw[0]),.60,places=5)
        b[:,47]=float('nan')
        with self.assertRaises(ValueError):
            p(b,None)
