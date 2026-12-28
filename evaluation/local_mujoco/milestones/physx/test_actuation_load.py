import unittest
import json
import numpy as np
from actuation_load import one,combine


class JointDemandTest(unittest.TestCase):
    def arrays(self):
        names=[f'joint{i}' for i in range(29)]
        hw={'order_physx':names[::-1],'actor_indices':list(range(29))[::-1],
            'kp_nm_per_rad':[1.]*28+[4.],'kd_nm_per_rad_s':[1.]*29}
        z={'record':json.dumps({'hz':200,'control_delay_ticks':[0,2,1]}),
           'bounds':np.repeat(np.array([0,0,-1,1,3,2.])[:,None],29,1),
           'joint_names':np.array(names),'control':np.zeros((3,36)),
           'state':np.zeros((12,87))}
        z['control'][1:,1]=.5
        z['control'][1:,7]=[1.3,-.25]
        z['state'][6:9,58]=2
        z['state'][9:,58]=-1
        z['state'][11,29]=3.01
        return z,hw

    def test_original_pd_demand_and_limit_are_separate(self):
        z,h=self.arrays()
        names,row=one(z,h)
        self.assertEqual(names[0],'joint0')
        self.assertEqual(row['ticks'][0],8)
        self.assertEqual(row['clipped'][0],3)
        self.assertEqual(row['over_speed'][0],1)
        self.assertEqual(row['peak_raw_torque_ratio'][0],2.)
        self.assertEqual(row['peak_error'][0],1.)
        self.assertAlmostEqual(row['tracking2'][0],3.+3.*.25**2)
        combo=combine([row,row])
        self.assertEqual(combo['by_axis']['active_count'][0],2)
        self.assertAlmostEqual(combo['by_axis']['clipped_pct'][0],37.5)
        self.assertEqual(combo['by_axis']['clipped_pct'][1],0.)
        self.assertIsNone(combine([]))

    def test_reject_misaligned_action(self):
        z,h=self.arrays()
        z['state'][5,58]=2
        with self.assertRaises(AssertionError):
            one(z,h)

    def test_work_is_signed_at_tick_of_force(self):
        z,h=self.arrays()
        z['state'][6,0]=.1
        z['state'][7,0]=-.05
        _,r=one(z,h)
        self.assertAlmostEqual(r['positive_j'][0],.3)
        self.assertAlmostEqual(r['absorbed_j'][0],.3)
