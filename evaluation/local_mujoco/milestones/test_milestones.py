import unittest
import numpy as np
from strict import sequence, landing, streaks


class Support(unittest.TestCase):
    def test_same_foot_and_one_tick_gap(self):
        for width in (8,20):
            a=np.zeros((width,1,2))
            a[:width//2,0,0]=35.
            a[width//2:,0,1]=35.
            self.assertEqual(sequence(a,35.,width),([], ''))
            a[:,0,0]=35.
            self.assertEqual(sequence(a,35.,width),([width], 'L'))
            a[width//2,0,0]=34.999
            self.assertEqual(sequence(a,35.,width),([], ''))

    def test_no_reuse_or_skipping(self):
        a=np.zeros((80,10,2))
        a[:,0,1]=36.
        a[:8,1,0]=40.
        a[16:,2:,0]=41.
        self.assertEqual(sequence(a,35.,8),([8], 'R'))
        a[8:16,1,0]=35.
        self.assertEqual(sequence(a,35.,8),(list(range(8,81,8)), 'R'+'L'*9))

    def test_flat(self):
        p=np.ones((101,4))
        p[:,0]=np.linspace(3.90,4.91,101)
        a=np.zeros((101,2))
        a[:8,0]=35.
        a[-8:,1]=35.
        self.assertTrue(landing(p,a,1,100.,200))
        self.assertFalse(landing(p,a,None,100.,200))
        self.assertFalse(landing(p,a,2,100.,200))
        self.assertFalse(landing(p,a,1,100.,500))
        a[-8,1]=34.999
        self.assertFalse(landing(p,a,1,100.,200))
        a[-8,1]=35.
        p[-1,0]=4.89
        self.assertFalse(landing(p,a,1,100.,200))
        p[-1,0]=4.91
        p[-1,3]=.79
        self.assertFalse(landing(p,a,1,100.,200))

    def test_recovery_after_mixed_window(self):
        a=np.zeros((11,1,2))
        a[:3,0,0]=36.
        a[3:,0,1]=35.
        self.assertEqual(sequence(a,35.,8),([11],'R'))
        self.assertEqual(streaks(a[:,0]>=35.)[-1].tolist(),[0,8])


if __name__ == '__main__':
    unittest.main()
