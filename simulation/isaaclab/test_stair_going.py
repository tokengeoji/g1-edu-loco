# Author: Codex (IIC)
"""Check physical course assignments and the strict width-specific stair exit criterion."""
from collections import Counter
from itertools import product
from unittest import TestCase

import numpy as np

from simulation.isaaclab.stair_course import Course, GAIT_RULE_ID, HEIGHTS_M, KINDS, TRAIN_GOINGS_M, geometry_batch, initial_batch
from simulation.isaaclab.stair_episode_analysis import measured_course_checks
from simulation.isaaclab.stair_safe_step_archive import recorded_course
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID, LoadedFootSlip
from simulation.isaaclab.stair_train import complete_conditions, condition_witnesses
from simulation.isaaclab.stair_verification import HELDOUT_GOINGS_M, TRIALS_PER_CONDITION, robust_plan, summarize_strata


class GoingTests(TestCase):
    def test_exit_replay_checks_each_foot_and_matches_online_boundary_inclusion(self):
        course = Course("down", .05, going_m=.25)
        geom = course.truth
        center_y = -8.
        torso = [1., center_y]
        x_end = geom["landing_end_x_m"]
        for side in (0, 1):
            for x, local_y, boundary in ((x_end + .002, 0., "far"), (course.start_bound - .001, 0., "rear"),
                                         (1., .75, "side"), (x_end, 0., None), (course.start_bound, 0., None)):
                feet = [torso, torso]
                feet[side] = [x, center_y + local_y]
                result = measured_course_checks(geom, torso, center_y, np.zeros(2), feet)
                label = ("left", "right")[side]
                expected = [] if boundary is None else [f"{label}_foot_{boundary}_boundary"]
                self.assertEqual(result["failed_checks"], expected)
                self.assertEqual(not result["failed_checks"], course.inside([x, local_y]))
        feet = [[1., course.half_width], [1., -course.half_width]]
        result = measured_course_checks(geom, [1., 0.], 0., np.array([0., 2.]), feet)
        self.assertCountEqual(result["failed_checks"], ["loaded_floor_top", "left_foot_side_boundary", "right_foot_side_boundary"])
        self.assertFalse(course.inside(feet[0]))

    def test_legacy_exit_replay_marks_missing_foot_and_floor_evidence_unknown(self):
        course = Course("up", .1)
        result = measured_course_checks(course.truth, [1., 1.], 0., None)
        self.assertEqual(result["failed_checks"], ["side_boundary"])
        self.assertIsNone(result["checks"]["loaded_floor_top"])
        self.assertIsNone(result["checks"]["left_foot_side_boundary"])
        self.assertIsNone(result["feet"]["right"])

    def test_audit_reconstructs_heldout_boxes_from_recorded_scene(self):
        for kind, edge in (("up", .80), ("down", .90), ("continuous", 1.11)):
            with self.subTest(kind=kind):
                source = Course(kind, .1, going_m=.265, steps=3, approach_m=edge)
                lane = dict(course=kind, rise_m=.1, course_geometry=source.metadata())
                self.assertEqual(recorded_course(lane).boxes, source.boxes)
                self.assertEqual(recorded_course(dict(lane, going_m=.265)).truth, source.truth)
                with self.assertRaisesRegex(ValueError, "dimensions"):
                    recorded_course(dict(lane, going_m=.285))

    def test_all_seventy_five_shapes_and_lateral_width(self):
        courses = geometry_batch(75)
        self.assertEqual(HEIGHTS_M, (.05, .065, .10, .15, .20))
        keys = [(c.kind, c.rise_m, c.going_m) for c in courses]
        self.assertCountEqual(keys, product(KINDS, HEIGHTS_M, TRAIN_GOINGS_M))
        for index, course in enumerate(courses):
            single = geometry_batch(1, index)[0]
            self.assertEqual(keys[index], (single.kind, single.rise_m, single.going_m))
            boxes = {b["name"]: b for b in course.boxes}
            for flight in (course.up_treads, course.down_treads):
                edges = []
                for name in flight:
                    box = boxes[name]
                    self.assertAlmostEqual(2 * box["size"][0], course.going_m)
                    self.assertAlmostEqual(2 * box["size"][1], 1.30)
                    edges.append(box["pos"][0] - box["size"][0])
                np.testing.assert_allclose(np.diff(edges), course.going_m)
        self.assertTrue(all(course.going_m == .35 for course in initial_batch(20)))

    def test_nominal_coverage_and_milestones_do_not_pool_goings(self):
        courses = geometry_batch(75)
        reports = []
        monitor = LoadedFootSlip()
        for tick in range(1, 501):
            monitor.observe(tick, (100., 100.), (0., 0.), 50.)
        slip = monitor.report()
        for i, c in enumerate(courses):
            support = dict(gait_rule_id=GAIT_RULE_ID, accepted_steps=500, gait_checked_ticks=500,
                           contact_balance_route_checked_ticks=500, forbidden_contact=None, min_torso_upright=1.,
                           route_exit_observed=False, gait_violation=None, outcome="complete", stopped_s=1.,
                           ascent_levels=4 if c.up_treads else 0, descent_levels=4 if c.down_treads else 0,
                           upper_crossed_s=.5 if c.kind == "continuous" else None, upper_support_s=None, **slip)
            reports.append(dict(slot=i, course=c.kind, rise_m=c.rise_m, going_m=c.going_m, outcome="complete",
                                gait_rule_id=GAIT_RULE_ID, accepted_ticks=500, policy_steps=50, support=support,
                                rejected_candidate=None))
        covered, required = complete_conditions(reports, courses)
        self.assertEqual(covered, required)
        self.assertEqual(len(covered), 75)
        self.assertEqual(len(condition_witnesses(reports)), 75)
        if GAIT_RULE_ID == SAFE_GAIT_RULE_ID:
            del reports[0]["support"]["slip_checked_ticks"]
            with self.assertRaisesRegex(RuntimeError, "inconsistent completion"):
                complete_conditions(reports, courses)
            reports[0]["support"]["slip_checked_ticks"] = 500
        reports[0]["outcome"] = "course_exit"
        self.assertEqual(len(complete_conditions(reports, courses)[0]), 74)
        reports[0]["going_m"] = .35
        with self.assertRaises(RuntimeError):
            complete_conditions(reports, courses)

    def test_independent_plan_tests_every_width_without_pooling_or_allowed_failures(self):
        trials = robust_plan()["trials"]
        self.assertEqual(len({t["id"] for t in trials}), len(trials))
        self.assertEqual(len({t["seed"] for t in trials}), len(trials))
        self.assertFalse(set(HELDOUT_GOINGS_M) & set(TRAIN_GOINGS_M))
        totals = Counter((t["cohort"], t["course"], t["rise_mm"], t["going_m"]) for t in trials)
        self.assertEqual(len(totals), 105)
        self.assertEqual(len(trials), 3360)
        self.assertEqual(set(totals.values()), {TRIALS_PER_CONDITION})
        wins = totals.copy()
        self.assertTrue(summarize_strata(totals, wins)[1])
        key = ("heldout", "down", 200, HELDOUT_GOINGS_M[0])
        wins[key] -= 1
        self.assertFalse(summarize_strata(totals, wins)[1])
        del wins[key], totals[key]
        self.assertFalse(summarize_strata(totals, wins)[1])
