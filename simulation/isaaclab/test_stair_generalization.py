# Author: Codex (IIC)
"""Regression checks for matched geometry and native stereo perturbations."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulation.isaaclab.stair_course import KINDS
from simulation.isaaclab.stair_generalization import (
    BASE_GOING, BASE_RISE, FACTORS, GOINGS, OCCLUSION_COLUMNS, OCCLUSION_ROWS, RISES,
    SensorStress, StressCourse, trial_plan,
)


class StressTests(unittest.TestCase):
    def test_each_continuous_flight_uses_its_assigned_heights_without_mutating_the_course(self):
        row, = trial_plan(["continuous"], ["irregular"], 1, 731)
        course = StressCourse(row, True)
        views = []

        def verifier(stage, paths, view, lane_y):
            views.append(view)
            names = view.up_treads or view.down_treads
            boxes = {b["name"]: b for b in view.boxes}
            tops = [boxes[n]["pos"][2] + boxes[n]["size"][2] for n in names]
            z0, sign = (0., 1.) if view.up_treads else (course.truth["upper_z_m"], -1.)
            actual = sign * np.diff([z0, *tops])
            np.testing.assert_allclose(actual, view.rise_m)
            goings = [2 * boxes[n]["size"][0] for n in names]
            return dict(tread_count=len(names), ascent_rises_m=actual.tolist() if view.up_treads else [],
                        descent_drops_m=actual.tolist() if view.down_treads else [],
                        tread_depth_range_m=[min(goings), max(goings)], width_range_m=[1.3, 1.3],
                        adjacent_edge_spacing_range_m=[min(goings[:-1]), max(goings[:-1])])

        with patch("simulation.isaaclab.stair_course.measure_tread_colliders", side_effect=verifier):
            result = course.measure_colliders(None, {}, course, 8.)
        self.assertEqual([(len(v.up_treads), len(v.down_treads)) for v in views], [(4, 0), (0, 4)])
        self.assertEqual((len(course.up_treads), len(course.down_treads), course.rise_m), (4, 4, BASE_RISE))
        self.assertEqual(result["tread_count"], 8)
        np.testing.assert_allclose(result["ascent_rises_m"], course.expected_heights["ascent"])
        np.testing.assert_allclose(result["descent_drops_m"], course.expected_heights["descent"])
        np.testing.assert_allclose(result["tread_depth_range_m"], [min(GOINGS), max(GOINGS)])

    def test_paired_routes_have_equal_extents_and_distinct_interventions(self):
        plan = trial_plan(KINDS, FACTORS, 2, 731)
        self.assertEqual(plan, trial_plan(KINDS, FACTORS, 2, 731))
        self.assertEqual(len({row["id"] for row in plan}), len(KINDS) * len(FACTORS) * 2)
        for row in plan:
            factor = row["factor"]
            control, changed = (StressCourse(row, treat) for treat in (False, True))
            self.assertEqual(control.truth, changed.truth)
            for direction, names in (("ascent", changed.up_treads), ("descent", changed.down_treads)):
                if not names:
                    continue
                boxes = {box["name"]: box for box in changed.boxes}
                top = np.array([boxes[n]["pos"][2] + boxes[n]["size"][2] for n in names])
                sign = 1 if direction == "ascent" else -1
                origin = 0. if direction == "ascent" else 4 * BASE_RISE
                rises = sign * np.diff(np.r_[origin, top])
                goings = np.array([2 * boxes[n]["size"][0] for n in names])
                np.testing.assert_allclose(np.sort(rises), sorted(RISES) if factor in ("rises", "irregular")
                                           else [BASE_RISE] * 4)
                np.testing.assert_allclose(np.sort(goings), sorted(GOINGS) if factor in ("goings", "irregular")
                                           else [BASE_GOING] * 4)
                for n, height in zip(names, top):
                    self.assertAlmostEqual(changed.support_height(boxes[n]["pos"]), height)
            self.assertEqual(control.terrain_static_friction, 1.)
            self.assertEqual(changed.terrain_dynamic_friction,
                             {"low_friction": .50, "high_friction": 1.15}.get(factor, 1.))

    def test_native_frame_age_and_occlusion_roi_are_isolated_by_lane(self):
        stress = SensorStress(["control", "depth_delay", "occlusion"])
        scene = torch.ones((3, 36, 64), dtype=torch.float32)
        rr, cc = slice(*OCCLUSION_ROWS), slice(*OCCLUSION_COLUMNS)
        ticks = [0, 17, 34, 50, 67]
        for frame, tick in enumerate(ticks):
            scene.fill_(frame + 1.)
            used = stress.apply(scene, tick)
            self.assertTrue(torch.equal(scene[0], used[0]))
            self.assertTrue(torch.equal(torch.full_like(scene[1], max(0, frame-2)+1.), used[1]))
            self.assertEqual(stress.exposures[-1]["lanes"][1]["source_tick"], ticks[max(0, frame-2)])
            self.assertTrue(used[2, rr, cc].isnan().all())
            self.assertEqual(int(used[2].isnan().sum()), 120)
            self.assertEqual(int((used[2].nan_to_num(nan=frame+1.) != scene[2]).sum()), 0)
            self.assertTrue(scene.isfinite().all())
        with self.assertRaises(ValueError):
            stress.apply(scene, ticks[-1])


if __name__ == "__main__":
    unittest.main()
