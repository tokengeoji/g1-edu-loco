import json
import unittest

import numpy as np

from demand_phase import phase,summarize
from cross_report import test_pair as paired_p


class CommandPhaseTest(unittest.TestCase):
    def data(self):
        names=[str(i) for i in range(29)]
        hw={'order_physx':names,'kp_nm_per_rad':[4.]*29,'kd_nm_per_rad_s':[1.]*29}
        d={'id':'sample','ticks':[4,8]}
        z={'record':json.dumps({'hz':200,'id':'sample'}),
           'bounds':np.repeat(np.array([0,0,-1,1,3,2.])[:,None],29,1),
           'joint_names':np.array(names),'control':np.zeros((3,36)),
           'state':np.zeros((12,87))}
        z['control'][1:,1]=.5
        return z,hw,d

    def test_saturating_at_command_issue(self):
        z,h,d=self.data()
        z['control'][1,7]=.55
        z['state'][4:8,58]=2.
        result=phase(z,h,d)
        x=result['demand','0']
        self.assertEqual((x['level'],x['phase'],x['duration_ms']),(1,0,20))
        self.assertTrue(x['detected_on_issue'])
        self.assertAlmostEqual(x['excess_target_mrad'],50.)
        y=summarize([{},result])
        self.assertEqual((y['no_saturation'],y['no_overrun']),(1,1))
        self.assertEqual(y['axes']['demand_0']['prior_support'],{1:1})

    def test_saturating_while_held(self):
        z,h,d=self.data()
        z['state'][4,29]=-4.
        z['state'][5,58]=2.
        out=phase(z,h,d)
        self.assertEqual(out['speed','0']['phase'],0)
        first=out['demand','0']
        self.assertEqual((first['level'],first['phase'],first['duration_ms']),(1,1,5))
        self.assertFalse(first['detected_on_issue'])

    def test_reject_unmodeled_delay(self):
        z,h,d=self.data()
        z['record']=json.dumps({'hz':200,'id':'sample','control_delay_ticks':[0,2,1]})
        with self.assertRaises(AssertionError):
            phase(z,h,d)

    def test_discordant_pairs(self):
        self.assertEqual(paired_p({'gained':0,'lost':0}),1.)
        self.assertAlmostEqual(paired_p({'gained':0,'lost':5}),.0625)
        self.assertAlmostEqual(paired_p({'gained':5,'lost':0}),.0625)
