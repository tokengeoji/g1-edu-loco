# Author: Codex
"""Contract checks for the sequential stair training profile."""

import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter

import numpy as np

from simulation.isaaclab.stair_course import LANDING, Contact
from simulation.isaaclab.stair_sequential import TERMS, SequentialTracker, panel, sustained_excess


def scenario(outcome, extra_ticks=0, lane=0):
    c = panel(1, 2)[lane]
    tracker = SequentialTracker(c, 35, ((0, 1), (2, 3)))
    sums = Counter()

    def walk(ticks, surface, x, *, steady=True, fall=False):
        contacts = [Contact(surface, i, 180.0, 0.0, True, (x, 0., 0.)) for i in (0, 1)]
        xyz = np.array([x, 0.0, c.support_height((x, 0)) + 0.78])
        for _ in range(ticks):
            terms, reason = tracker.step(
                xyz,
                [0.0 if steady else 0.5, 0.0, 0.0],
                0.0 if fall else 1.0,
                contacts,
                None,
                None,
                None,
                foot_xyz=[xyz, xyz],
                nonfoot_impact=None,
                yaw_rate=0.0,
            )
            sums.update(terms)
            if reason:
                break

    if outcome == "fall":
        walk(1, c.approach_name, 0.0, fall=True)
    else:
        walk(500 + extra_ticks, c.approach_name, 0.0)
        for name in tracker.route:
            if outcome == "timeout" and name == tracker.route[-1]:
                break
            x = next(b["pos"][0] for b in c.boxes if b["name"] == name)
            walk(20, name, x)
        if outcome == "timeout":
            walk(5000, c.approach_name, 0.0, steady=False)
        elif outcome == "late_fall":
            walk(1, tracker.route[-1], x, fall=True)
        elif outcome == "arrived_timeout":
            walk(5000, LANDING, c.truth["finish_x_m"] + 0.01, steady=False)
        else:
            walk(500, LANDING, c.truth["finish_x_m"] + 0.01)
    return dict(sums), tracker


class SequentialTest(unittest.TestCase):
    def test_courses(self):
        cases = panel(1, 288)
        self.assertEqual(Counter(c.kind for c in cases), {"up": 144, "down": 144})
        for lane, c in enumerate(cases):
            self.assertEqual((c.kind, c.steps, c.horizon_s), (("up", "down")[lane % 2], 4, 10))
            self.assertEqual((c.rise_m, c.going_m), (0.17, 0.33))
            self.assertEqual(c.metadata()["proposed_course_mix"], {"up": 0.5, "down": 0.5})
            route = c.up_treads + c.down_treads
            self.assertEqual(len(route), 4)
            tiles = [b for b in c.boxes if b["name"] in route]
            self.assertEqual(len(tiles), 4)
            tops = [c.spawn_floor_z] + [b["pos"][2] + b["size"][2] for b in tiles]
            np.testing.assert_allclose(np.diff(tops), 0.17 if c.kind == "up" else -0.17)
            np.testing.assert_allclose([2 * b["size"][0] for b in tiles], 0.33)
            np.testing.assert_allclose(np.diff([b["pos"][0] for b in tiles]), 0.33)
            self.assertAlmostEqual(c.truth["end_x_m"] - c.truth["start_x_m"], 1.32)
            self.assertAlmostEqual(abs(c.truth["landing_z_m"] - c.spawn_floor_z), 0.68)
        for stage, count in ((0, 2), (2, 288), (10, 288), (1, 0), (1, 3)):
            with self.assertRaises(ValueError):
                panel(stage, count)

    def test_only_one_stage_and_no_legacy_resume(self):
        from simulation.isaaclab.stair_sequential_train import supervise

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root, num_envs=2, ppo50_init=True, ppo50="ppo", model="model", seed=1)
            marker = root / "stage-1-complete.json"
            marker.write_text("{}")
            with self.assertRaises(ValueError):
                supervise(args)
            marker.unlink()

            def launch(argv, **kwargs):
                self.assertEqual(argv[argv.index("--job") + 1], "stage")
                self.assertEqual(argv[argv.index("--num-envs") + 1], "2")
                marker.write_text("{}")
                return SimpleNamespace(returncode=0)

            with patch("subprocess.run", side_effect=launch) as run:
                supervise(args)
                supervise(args)
                run.assert_called_once()
            (root / "courses.json").write_text('{"rise_m": 0.14}')
            with self.assertRaises(ValueError):
                supervise(args)

    def test_descent_reward(self):
        reward, tracker = scenario("complete", lane=1)
        self.assertTrue(tracker.report()["success_terminated"])
        self.assertEqual((tracker.down.levels, reward["step"], reward["destination"]), (4, 6., 4.))

    def test_reward_order(self):
        fast, t = scenario("complete")
        self.assertEqual(set(fast), set(TERMS))
        self.assertTrue(t.report()["success_terminated"])
        self.assertEqual(
            (t.tick, fast["step"], fast["destination"], fast["standing"]), (1080, 6.0, 4.0, 1.0)
        )
        self.assertAlmostEqual(fast["time"], -0.004 * 108)
        slow, _ = scenario("complete", 500)
        missed, t = scenario("timeout")
        self.assertEqual((t.outcome, missed["unfinished"]), ("deadline", -2.0))
        fallen, _ = scenario("fall")
        totals = [sum(r.values()) for r in (fast, slow, missed, fallen)]
        self.assertTrue(all(a > b for a, b in itertools.pairwise(totals)))
        late, _ = scenario("late_fall")
        self.assertEqual((late["step"], late["failure"], late["unfinished"]), (6.0, -10.0, 0.0))
        arrived, t = scenario("arrived_timeout")
        self.assertFalse(t.report()["success_terminated"])
        self.assertEqual(
            (arrived["destination"], arrived["standing"], arrived["unfinished"]), (4.0, 0.5, 0.0)
        )

    def test_consecutive_limits(self):
        counts = np.zeros((2, 29), int)
        for i in range(100):
            flags = np.zeros_like(counts, bool)
            flags[0, 0] = i < 49 or i >= 50
            flags[i % 2, 1] = True
            counts = sustained_excess(counts, flags)
            self.assertEqual(counts.max() >= 50, i == 99)

    def test_urdf_position_trip_at_150_ticks_and_speed_torque_at_50(self):
        import torch
        from simulation.isaaclab.stair_sequential import hardware_trip, urdf_position_bounds
        from simulation.isaaclab.stair_policy import _contract_rows

        names = list(_contract_rows())
        bounds = urdf_position_bounds(names, "cpu")
        j = names.index("left_ankle_roll_joint")
        self.assertEqual(bounds[:, j].tolist(), [-0.2618, 0.2618])
        self.assertEqual(bounds[0, names.index("left_knee_joint")].item(), -0.087267)
        # The closest in-range PhysX float must remain inside the source decimal.
        q = bounds.mean(dim=0).expand(5, -1).clone()
        q[0, j] = torch.tensor(0.26179999113082886, dtype=torch.float32)
        q[1, j] = bounds[1, j] + 0.05
        q[2, j] = bounds[0, j] - 0.050001
        q[3, j] = bounds[0, j] - 0.001
        v, t = torch.zeros_like(q), torch.zeros_like(q)
        v[4, j], t[4, j] = 2, -2
        cap = torch.ones(len(names))
        counts = torch.zeros(3, *q.shape, dtype=torch.int32)
        for tick in range(1, 152):
            if tick == 149:
                q[3, j] = bounds[0, j]
            if tick == 150:
                q[3, j] -= 0.001
            counts, trips = hardware_trip(q, v, t, bounds, cap, cap, counts)
            self.assertEqual(trips.any(dim=(0, 2)).tolist(), [False, tick >= 150, True, False, tick >= 50])
        self.assertEqual(trips[:, 4, j].tolist(), [False, True, True])

    def test_evaluation_counts_use_actual_triggers_and_disjoint_courses(self):
        from simulation.isaaclab.stair_sequential_train import evaluation_counts

        courses = panel(1, 8)
        rows = [dict(outcome="complete", success=True, support={"destination": True}) for _ in courses]
        rows[3].update(outcome="hardware_limit_exceeded", success=False,
                       rejected_candidate={"violations": [{"kind": k} for k in
                                           ("position_rad", "position_rad", "velocity_rad_s")]})
        summary = evaluation_counts(rows, courses)
        self.assertEqual(summary["hardware_terminations"], dict(total=1, position=1, torque=0, speed=1))
        self.assertEqual(summary["course_counts"], {
            "up": dict(lanes=4, destination=4, success=4),
            "down": dict(lanes=4, destination=4, success=3),
        })
        self.assertEqual(sum(group["lanes"] for group in summary["course_counts"].values()), 8)


if __name__ == "__main__":
    unittest.main()
