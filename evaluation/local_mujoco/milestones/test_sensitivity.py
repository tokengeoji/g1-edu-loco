import unittest

import numpy as np

from flex_panel import sign_test
from pitch_sensitivity import samples, parameters


class Sensitivity(unittest.TestCase):
    def test_same_unmodified_center(self):
        x=np.linspace(-.1,.1,42)
        p=parameters(x)
        np.testing.assert_array_equal(x,p[0])
        for index,j in enumerate((20,24,25)):
            lo,hi=p[1+2*index:3+2*index]
            np.testing.assert_array_equal(np.flatnonzero(lo!=hi),[j])
            np.testing.assert_allclose(.5*(lo+hi),x,atol=1.e-15,rtol=0)

    def test_common_approaches(self):
        rows=samples()
        self.assertEqual(len(rows),36)
        self.assertEqual(len({x['seed'] for x in rows}),36)
        for low in range(40,70,5):
            group=[r for r in rows if low/100<=r['dist_to_first_step_m']<(low+5)/100]
            self.assertEqual(sorted(r['speed'] for r in group),[.45,.5,.5,.5,.5,.55])
            self.assertTrue(all(abs(r['initial_y_m'])<=.10 and r['direction']=='DOWN' for r in group))

    def test_exact_two_sided(self):
        self.assertEqual(sign_test(0,0),1.)
        self.assertEqual(sign_test(3,3),1.)
        self.assertEqual(sign_test(0,6),.03125)
        self.assertEqual(sign_test(7,2),sign_test(2,7))


if __name__=='__main__':
    unittest.main()
