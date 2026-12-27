import json
import unittest
import numpy as np
from missed_tread import inspect, stop_reason


class MissedTread(unittest.TestCase):
    def test_guard_boundary(self):
        s=np.zeros((150,87))
        z=dict(joint_names=np.array([str(i) for i in range(29)]),state=s,
               bounds=np.stack([np.full(29,x) for x in (-1,1,-1,1,2,3)]))
        s[1:,2]=1.01
        self.assertEqual(stop_reason(z,500),[])
        s[0,2]=1.01
        self.assertEqual(stop_reason(z,500),['2_angle_continuous'])
        s[-1,3]=1.06
        self.assertIn('3_angle_0.05',stop_reason(z,500))
        s[-20:,29]=2.01
        self.assertIn('0_speed_continuous',stop_reason(z,200))

    def test_changing_feet_does_not_count(self):
        names=['left_ankle_roll_link','right_ankle_roll_link','right_knee_link','right_ankle_pitch_link']
        geom=['iic_tread_'+str(i) for i in range(1,11)]+['iic_landing']
        rec=dict(id='case',di='DOWN',n=10,outcome='exit',hz=200,weight_n=100.,steps=25)
        d=dict(id='case',level=0,seq='',ticks=[],contacts={})
        c=np.zeros((24,9))
        c[:,0]=np.arange(1,25)
        c[:,3:5]=[35.,1.]
        c[:8,1]=np.arange(8)%2
        c[:8,5:8]=[1.1,0.,1.62]
        c[8:,1:3]=[1,1]
        c[8:,5:8]=[1.4,0.,1.44]
        x=np.zeros((len(c),15))
        x[:,:8]=c[:,:8]
        x[:,10]=35.
        z=dict(record=json.dumps(rec),body_names=np.array(names),geom_names=np.array(geom),contacts=c,
               contact_extra=x,joint_names=np.array([str(i) for i in range(29)]),state=np.zeros((25,87)),
               bounds=np.stack([np.full(29,b) for b in (-1,1,-1,1,2,3)]))
        out=inspect(z,d)
        self.assertEqual(out['later'],'R2')
        self.assertTrue(out['later_exact'])
        self.assertFalse(out['pending_exact'])
        self.assertAlmostEqual(out['offset_mm'],110.)
        self.assertEqual(list(out['ms']),[5.,5.])
        x[8:,10]=15.
        self.assertFalse(inspect(z,d)['later_exact'])
