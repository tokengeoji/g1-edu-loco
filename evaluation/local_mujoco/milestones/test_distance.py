"""Protect the distinction between episode success, first fault, and surface support."""
import unittest

import numpy as np

from distance_panels import tally
from distance_faults import first_event


class Panels(unittest.TestCase):
    def test_overlap_not_minimum(self):
        rows=[dict(id=k,outcome='complete',safe=k!='d') for k in 'abcd']
        top={k:dict(geometry=k!='a',landing=True,contact=False) for k in 'abc'}
        face={k:dict(ok=k!='b') for k in 'abc'}
        self.assertEqual(tally(rows,top,face),dict(n=4,complete=4,safe=3,confirmed=2,horizontal=2,both=1))

    def test_no_joint_or_body_fault(self):
        z=self.trace()
        z['state'][1,:]=[.5,2.,3.]
        self.assertEqual(first_event(z),(None,None))

    @staticmethod
    def trace():
        return dict(state=np.zeros((6,3)),bounds=np.array([[-1.],[1.],[-.5],[.5],[2.],[3.]]),
                    joint_names=np.array(['ankle']),body_names=np.array([
                        'left_ankle_roll_link','right_ankle_roll_link','right_knee_link']),
                    contact_extra=np.array([[1,0],[2,1],[4,0]]))

    def test_tick_order(self):
        z=self.trace()
        z['state'][1,0]=-.50001
        z['state'][3,1]=-2.1
        z['state'][4,2]=3.1
        self.assertEqual(first_event(z),(2,'low_ankle'))
        z['state'][1,0]=-.5
        self.assertEqual(first_event(z),(4,'speed_ankle'))
        z['contact_extra'][1,1]=2
        self.assertEqual(first_event(z),(2,'contact_right_knee_link'))
        z['state'][0,2]=-3.1
        self.assertEqual(first_event(z),(1,'torque_ankle'))


if __name__=='__main__':
    unittest.main()
