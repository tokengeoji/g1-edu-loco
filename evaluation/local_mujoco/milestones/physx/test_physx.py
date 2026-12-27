"""Regression checks on the independent PhysX tick adjudicator."""
import unittest

import numpy as np

from check_ticks import crossing, rebuild_contacts


class PhysXSupport(unittest.TestCase):
    def test_support_requires_same_leg(self):
        f=np.zeros((16,2))
        f[:4,0]=35.
        f[4:8,1]=35.
        self.assertIsNone(crossing(f,0,35.))
        f[8:,0]=35.
        self.assertEqual(crossing(f,0,35.),(16,0))
        self.assertIsNone(crossing(f,9,35.))

    def samples(self):
        meta={'links':['left_ankle_roll_link','right_ankle_roll_link','right_knee_link'],
              'terrain':[(['iic_tread_1'],[0])]}
        raw={'load':np.zeros((1,1,14,2)),'active':np.ones((1,1),bool),'contact':np.zeros((4,13))}
        c=raw['contact']
        c[:,0]=1
        c[:,2]=[0,0,1,2]
        c[:,5]=[10.,25.,300.,1.]
        c[:,11]=[1.,.96,.1,.01]
        c[:,12]=.001
        raw['load'][0,0,0,0]=35.
        return raw,meta

    def test_contact_filters(self):
        raw,meta=self.samples()
        _,normal,vertical,other=rebuild_contacts(raw,meta)
        self.assertEqual(normal.sum(),35.)
        self.assertEqual(vertical.sum(),34.)
        self.assertEqual(other[0],[(1,'right_knee_link')])

    def test_invalid_indices(self):
        for index in range(5):
            raw,meta=self.samples()
            raw['contact'][3,index]=-1
            with self.assertRaises(ValueError):
                rebuild_contacts(raw,meta)

    def test_foot_order(self):
        raw,meta=self.samples()
        meta['links'].reverse()
        with self.assertRaises(ValueError):
            rebuild_contacts(raw,meta)


if __name__=='__main__':
    unittest.main()
