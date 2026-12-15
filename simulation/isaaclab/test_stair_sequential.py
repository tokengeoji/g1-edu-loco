# Author: Codex
"""Contract checks for the sequential stair training profile."""

import itertools
import unittest
from collections import Counter

import numpy as np

from simulation.isaaclab.stair_course import LANDING, Contact
from simulation.isaaclab.stair_sequential import GEOMETRIES, TERMS, SequentialTracker, panel, sustained_excess


def scenario(outcome, extra_ticks=0):
    c = panel(1, 4)[0]
    tracker = SequentialTracker(c, 35, ((0, 1), (2, 3)))
    sums = Counter()

    def walk(ticks, surface, x, *, steady=True, fall=False):
        contacts = [Contact(surface, i, 180.0, 0.0, True) for i in (0, 1)]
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
        for name in c.up_treads:
            if outcome == "timeout" and name == c.up_treads[-1]:
                break
            x = next(b["pos"][0] for b in c.boxes if b["name"] == name)
            walk(20, name, x)
        if outcome == "timeout":
            walk(5000, c.approach_name, 0.0, steady=False)
        elif outcome == "late_fall":
            walk(1, c.up_treads[-1], x, fall=True)
        elif outcome == "arrived_timeout":
            walk(5000, LANDING, c.truth["finish_x_m"] + 0.01, steady=False)
        else:
            walk(500, LANDING, c.truth["finish_x_m"] + 0.01)
    return dict(sums), tracker


class SequentialTest(unittest.TestCase):
    def test_courses(self):
        for stage in range(1, 11):
            cases = panel(stage, 144)
            counts = Counter((c.rise_m, c.going_m) for c in cases)
            self.assertEqual(
                counts, dict.fromkeys(GEOMETRIES, 16) if stage == 10 else {GEOMETRIES[stage - 1]: 144}
            )
            self.assertEqual(sum(c.steps == 12 for c in cases), 36)
            self.assertTrue(
                all(
                    c.horizon_s == (20 if c.steps == 12 else 18 if c.kind == "continuous" else 10)
                    for c in cases
                )
            )

    def test_reward_order(self):
        fast, t = scenario("complete")
        self.assertEqual(set(fast), set(TERMS))
        self.assertTrue(t.report()["success_terminated"])
        self.assertEqual(
            (t.tick, fast["step"], fast["destination"], fast["standing"]), (1080, 60.0, 40.0, 10.0)
        )
        self.assertAlmostEqual(fast["time"], -0.04 * 108)
        slow, _ = scenario("complete", 500)
        missed, t = scenario("timeout")
        self.assertEqual((t.outcome, missed["unfinished"]), ("deadline", -20.0))
        fallen, _ = scenario("fall")
        totals = [sum(r.values()) for r in (fast, slow, missed, fallen)]
        self.assertTrue(all(a > b for a, b in itertools.pairwise(totals)))
        late, _ = scenario("late_fall")
        self.assertEqual((late["step"], late["failure"], late["unfinished"]), (60.0, -100.0, 0.0))
        arrived, t = scenario("arrived_timeout")
        self.assertFalse(t.report()["success_terminated"])
        self.assertEqual(
            (arrived["destination"], arrived["standing"], arrived["unfinished"]), (40.0, 5.0, 0.0)
        )

    def test_consecutive_limits(self):
        counts = np.zeros((2, 29), int)
        for i in range(100):
            flags = np.zeros_like(counts, bool)
            flags[0, 0] = i < 49 or i >= 50
            flags[i % 2, 1] = True
            counts = sustained_excess(counts, flags)
            self.assertEqual(counts.max() >= 50, i == 99)


if __name__ == "__main__":
    unittest.main()
