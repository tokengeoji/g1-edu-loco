"""Completion is distinct from contact, joint-angle and per-tread support checks."""
import unittest

import numpy as np

from completion_risk import stats
from guard_axes import triggering_axes


def trial(urdf=False, edu=False, contact=False, vertical=True, complete=True):
    joint={'left_knee_joint':[1,.006,5.]}
    return dict(outcome='complete' if complete else 'guard', level=10, flat=True,
                seq='LRLRLRLRLR', vertical_support=vertical,
                contacts={'right_knee_link':{'peak_n':500}} if contact else {},
                axis=dict(urdf=joint if urdf else {}, edu=joint if edu else {},
                          velocity={}, torque={}, raw_target=joint),
                safe=complete and not (urdf or edu or contact))


class CompletionRiskTest(unittest.TestCase):
    def test_overlap(self):
        got=stats([trial(True,True,True),trial(edu=True),trial(complete=False,urdf=True)])
        self.assertEqual(got['angle_all']['urdf'],2)
        self.assertEqual(got['angle_completed']['urdf'],1)
        self.assertEqual(got['angle_completed']['edu_only'],1)
        self.assertEqual(got['angle_completed']['edu_only_by_joint'],{'left_knee_joint':1})
        self.assertEqual(got['alternating']['both'],1)
        self.assertEqual(got['alternating']['safe'],0)

    def test_raw_target_and_vertical(self):
        got=stats([trial(),trial(vertical=False,contact=True)])
        self.assertEqual(got['completions']['preclip_target_outside'],2)
        self.assertEqual(got['completions']['safe'],1)
        self.assertEqual(got['completions']['actual_limits'],0)
        self.assertEqual(got['plus_vertical']['n'],1)
        self.assertIsNone(got['angle_all']['urdf_median_if_exceeded_deg'])

    def test_no_completions(self):
        got=stats([trial(complete=False)])
        self.assertIsNone(got['angle_completed']['urdf_peak_deg'])
        self.assertEqual(got['completions']['n'],0)
        self.assertIsNone(got['completions']['nonfoot_peak_normal_N_median'])



class GuardTest(unittest.TestCase):
    def test_sign_and_duration(self):
        limits = dict(position_limit_ticks=3, torque_speed_limit_ticks=2,
                      position_trip_immediate_excess_rad=.05)
        bounds = np.array([[-1.],[1.],[0.],[1.],[4.],[8.]])
        def check(data):
            return triggering_axes(np.array(data), bounds, ['q'], limits)
        self.assertEqual(check([[-.01,0,0]]),[])
        self.assertEqual(check([[1.04,0,0]]),[])
        self.assertEqual(check([[1.06,0,0]]),['q+'])
        self.assertEqual(check([[-1.01,0,0]]*3),['q-'])
        self.assertEqual(check([[0.,-4.1,8.1]]*2),['q speed','q torque'])
