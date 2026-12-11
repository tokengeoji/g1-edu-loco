# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_course import (
    Course, CourseTracker, Contact, IMPACT_GAIT_RULE_ID, PRIOR_IMPACT_COURSE_SHA256,
    SAFE_GAIT_RULE_ID, common_gait_rule, compatible_course_source, strict_course_report_valid,
)
from simulation.isaaclab.stair_slip import LoadedFootSlip, slip_report_valid
from simulation.isaaclab.stair_slip_replay import replay_loads


class SlipTests(unittest.TestCase):
    def test_gait_provenance_and_compatible_v2_source(self):
        safe, original = (Course("up", .15, safe_finish=safe) for safe in (True, False))
        self.assertEqual(common_gait_rule((safe,)), SAFE_GAIT_RULE_ID)
        self.assertEqual(common_gait_rule((original,)), IMPACT_GAIT_RULE_ID)
        with self.assertRaises(ValueError):
            common_gait_rule((original, safe))
        self.assertTrue(compatible_course_source(PRIOR_IMPACT_COURSE_SHA256, "new", IMPACT_GAIT_RULE_ID))
        self.assertFalse(compatible_course_source(PRIOR_IMPACT_COURSE_SHA256, "new", SAFE_GAIT_RULE_ID))
        self.assertFalse(compatible_course_source("different", "new", IMPACT_GAIT_RULE_ID))

    def test_duration_distance_window_independent_and_tolerances_inclusive(self):
        def apply(speeds, load=100.):
            monitor = LoadedFootSlip()
            for i, speed in enumerate(speeds, 1):
                monitor.observe(i, [load, 100.], [load*speed, 0.], 10.)
            return monitor
        self.assertIsNone(apply([.45] * 10).witness)
        self.assertEqual(apply([.1] * 11).witness["exceeded"], ["contiguous_duration"])
        self.assertEqual(apply([.46] * 10).witness["exceeded"], ["contiguous_path"])
        repeated = [.8] * 5 + [0.] + [.8] * 5
        self.assertEqual(apply(repeated).witness["exceeded"], ["rolling_excess_path"])
        self.assertIsNone(apply([.8] * 5 + [0.] * 500 + [.8] * 5).witness)
        self.assertIsNone(apply([12.] * 20, load=9.).witness)

    def test_symmetric_independent_feet_and_invalid_measurements(self):
        monitor = LoadedFootSlip()
        for tick in range(1, 11):
            monitor.observe(tick, [100.,100.], [80.,0.] if tick <= 5 else [0.,80.], 10.)
        self.assertIsNone(monitor.witness)
        self.assertTrue(slip_report_valid(monitor.report(), 10))
        with self.assertRaises(ValueError):
            monitor.observe(12, [1.,1.], [0.,0.], 10.)
        with self.assertRaises(ValueError):
            LoadedFootSlip().observe(1, [1.,1.], [float("nan"),0.], 10.)
        with self.assertRaises(ValueError):
            LoadedFootSlip().observe(1, [0.,1.], [1.,0.], 10.)

    def test_per_surface_replay_conserves_loaded_measurements_and_reset(self):
        loads = np.zeros((11, 2, 3, 3))
        loads[:,0,0] = [60.,60.,6.]
        loads[:,0,1] = [60.,60.,12.]
        loads[:,1,2] = [100.,100.,0.]
        report = replay_loads(np.arange(1,12), loads, 100., 11)
        self.assertEqual(report["slip_violation"]["accepted_tick"], 11)
        self.assertEqual(report["slip_violation"]["speed_m_s"], .15)
        with self.assertRaises(ValueError):
            replay_loads(np.arange(2,13), loads, 100., 11)
        with self.assertRaises(ValueError):
            replay_loads(np.arange(1,12), loads[..., :2], 100., 11)

    def test_safe_course_stops_before_credit_but_preserves_v2(self):
        for safe, expected in ((True,"loaded_foot_slip"), (False,None)):
            course = Course("up", .15, safe_finish=safe)
            tracker = CourseTracker(course, 40., ((0,1),(2,3)))
            for _ in range(5):
                terms, outcome = tracker.step([0.,0.,.8], [0.,0.,0.], .95,
                    [Contact(course.approach_name, 0, 100., 1., True)], np.zeros(29),np.zeros(29),[0.,0.,0.],
                    foot_xyz=np.zeros((2,3)), heading_forward_x=1., nonfoot_upward_load_n=0., nonfoot_impact=None)
            self.assertEqual(outcome, expected)
            self.assertEqual(terms["finish"], 0)
            if safe:
                self.assertEqual(tracker.report()["slip_violation"]["accepted_tick"],5)
                self.assertEqual(terms["hazard"],-.5)
            else:
                self.assertNotIn("slip_rule_id", tracker.report())

    def test_online_completion_requires_full_slip_record_at_finish(self):
        from simulation.isaaclab.test_stair_course import CourseTests
        course = Course("up", .15, safe_finish=True)
        tracker, step = CourseTests().track(course)
        for foot, tread in enumerate(course.up_treads):
            for _ in range(20):
                _, reason = step(tread, foot % 2)
                self.assertIsNone(reason)
        for _ in range(501):
            _, reason = step("iic_landing", None, vx=0., x=course.truth["finish_x_m"])
            if reason:
                break
        self.assertEqual(reason, "complete")
        report = tracker.report()
        self.assertTrue(strict_course_report_valid(report, expected_rule_id=SAFE_GAIT_RULE_ID))
        for key in ("slip_violation", "slip_checked_ticks", "slip_max_window_excess_m", "slip_loaded_ticks"):
            self.assertFalse(strict_course_report_valid({k:v for k,v in report.items() if k!=key},
                                                        expected_rule_id=SAFE_GAIT_RULE_ID))


if __name__ == "__main__":
    unittest.main()
