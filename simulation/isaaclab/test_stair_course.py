# Author: Codex (IIC)
"""Exercise the course state machine and audit existing MuJoCo reward receipts."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import unittest

import numpy as np

from simulation.isaaclab.stair_contacts import FOOT_NAMES, peak_body_contact, terrain_contact_links
from simulation.isaaclab.stair_course import (
    Contact, Course, CourseTracker, FLOOR, GAIT_RULE_ID, LEGACY_HEIGHTS_M, KINDS, LANDING, OrderedSupports,
    PHYSICS_DT, SUPPORT_STEPS, UPPER, WEIGHTS, initial_batch, strict_course_report_valid, terminal_reward,
)
from simulation.mujoco.terrain_scene import course_boxes


class CourseTests(unittest.TestCase):
    def test_initial_mixture_and_geometry(self):
        slots = initial_batch(20)
        self.assertEqual(Counter(course.kind for course in slots), {"up": 8, "down": 8, "continuous": 4})
        self.assertEqual({(c.kind, c.rise_m) for c in initial_batch(12)},
                         {(kind, height) for kind in KINDS for height in LEGACY_HEIGHTS_M})
        self.assertEqual(
            [(c.kind, c.rise_m) for c in slots],
            [(c.kind, c.rise_m) for i in range(20) for c in initial_batch(1, i)],
        )
        for course in slots:
            boxes, truth = course_boxes(KINDS[course.kind], step_height=course.rise_m)
            self.assertEqual([b for b in course.boxes if b["name"] != "iic_approach" or course.kind != "up"], boxes)
            self.assertEqual(course.truth["going_m"], .35)
            self.assertEqual(course.truth["step_count"], 4)
            self.assertEqual(course.truth["width_m"], 1.30)
            self.assertAlmostEqual(course.support_height((0., 0., 0.)), course.spawn_floor_z)
            self.assertEqual(course.truth["finish_x_m"], truth["finish_x_m"])

    def test_alternating_requires_order_and_continuity(self):
        for leading in range(2):
            order = OrderedSupports(4)
            qualifying = np.zeros((4, 2), dtype=bool)
            qualifying[3, leading] = True
            for tick in range(1, SUPPORT_STEPS + 1):
                self.assertEqual(order.update(qualifying, tick), 0.)
            qualifying[0, leading] = True
            for tick in range(SUPPORT_STEPS + 1, 2 * SUPPORT_STEPS):
                self.assertEqual(order.update(qualifying, tick), 0.)
            self.assertEqual(order.update(qualifying, 2 * SUPPORT_STEPS), .25)
            qualifying[1, leading] = True
            for tick in range(2 * SUPPORT_STEPS + 1, 3 * SUPPORT_STEPS + 1):
                self.assertEqual(order.update(qualifying, tick), 0.)
            qualifying[1, 1-leading] = True
            qualifying[2, leading] = True
            for tick in range(3 * SUPPORT_STEPS + 1, 5 * SUPPORT_STEPS + 1):
                gain = order.update(qualifying, tick)
                self.assertEqual(gain, .25 if tick in (4 * SUPPORT_STEPS, 5 * SUPPORT_STEPS) else 0.)

    def track(self, course):
        tracker = CourseTracker(course, 300. / 9.81, ((0, 1), (2, 3)))

        def step(surface, foot=0, *, vx=.5, x=0., slip=.01, top=True, y=0., upright=.9,
                 v=(0., 0., 0.), normal_n=40., heading=1., nonfoot=0., by_link=None, impact=None, feet=None):
            contacts = [Contact(surface, i, normal_n, slip, top) for i in ([0, 1] if foot is None else [foot])]
            root_z = course.support_height((x, y, 0.)) + .75
            return tracker.step([x, y, root_z], v, upright, contacts, np.zeros(29), np.zeros(29),
                                [vx, 0., 0.], foot_xyz=np.zeros((2, 3)) if feet is None else feet,
                                heading_forward_x=heading, nonfoot_upward_load_n=nonfoot,
                                nonfoot_support_by_link=by_link, nonfoot_impact=impact)

        return tracker, step

    def test_flight_gates_and_stop(self):
        course = Course("continuous", .065)
        tracker, step = self.track(course)
        down_start = course.truth["descent_start_x_m"]
        first_down = course.down_treads[0]
        for _ in range(SUPPORT_STEPS):
            terms, outcome = step(first_down)
        self.assertEqual(terms["support"], 0.)
        self.assertIsNone(outcome)

        for i, surface in enumerate(course.up_treads):
            for tick in range(SUPPORT_STEPS):
                terms, outcome = step(surface, i % 2)
                self.assertEqual(terms["support"], .25 if tick == SUPPORT_STEPS - 1 else 0.)
        for _ in range(SUPPORT_STEPS):
            terms, outcome = step(UPPER)
        self.assertEqual(terms["platform"], 0.)
        # Support on the first lower tread has qualified; the torso has yet to cross.
        for _ in range(SUPPORT_STEPS):
            terms, outcome = step(first_down)
        self.assertEqual(terms["support"], 0.)
        terms, outcome = step(first_down, x=down_start + .01)
        self.assertEqual((terms["platform"], terms["support"]), (.25, .25))
        for i, surface in enumerate(course.down_treads[1:], 1):
            for tick in range(SUPPORT_STEPS):
                terms, outcome = step(surface, i % 2)
                self.assertEqual(terms["support"], .25 if tick == SUPPORT_STEPS - 1 else 0.)
        for _ in range(140):
            terms, outcome = step(LANDING, None, x=course.truth["finish_x_m"])
        self.assertIsNotNone(tracker.landing_first_reached_s)
        self.assertEqual(tracker.velocity_command([0, 0, .75]), [0., 0., 0.])
        for _ in range(499):
            terms, outcome = step(LANDING, None, vx=0., x=course.truth["finish_x_m"])
        self.assertIsNone(outcome)
        terms, outcome = step(LANDING, None, vx=0., x=course.truth["finish_x_m"])
        self.assertEqual((outcome, terms["finish"], tracker.report()["stopped_s"]), ("complete", 4., 1.))
        self.assertEqual(tracker.report()["gait_rule_id"], GAIT_RULE_ID)
        self.assertEqual(tracker.report()["gait_checked_ticks"], tracker.tick)
        self.assertTrue(strict_course_report_valid(tracker.report()))

    def test_horizontal_shin_and_ankle_impacts_fail_on_first_loaded_tick(self):
        course = Course("up", .05)
        inventory = {link: (link,) for link in (*FOOT_NAMES, "left_knee_link", "right_ankle_pitch_link")}
        self.assertEqual(set(terrain_contact_links(inventory)), set(inventory))
        for link in ("left_knee_link", "right_ankle_pitch_link"):
            tracker, step = self.track(course)
            # A contact manifold can have unloaded points alongside a real horizontal impact.
            args = (np.array([[0., 0., 0.], [.85, 0., .04]]), np.array([[0., 0., 1.], [-1., 0., 0.]]),
                    np.array([0., -.0002]))
            surface = course.up_treads[0]
            self.assertIsNone(peak_body_contact(None, link, surface, np.zeros(2), *args))
            impact = peak_body_contact(None, link, surface, np.array([0., .5]), *args)
            for _ in range(SUPPORT_STEPS - 1):
                self.assertIsNone(step(surface)[1])
            terms, outcome = step(surface, impact=impact)
            self.assertEqual((outcome, terms["hazard"], terms["support"], terms["finish"]),
                             ("body_collision", -.5, 0., 0.))
            witness = tracker.report()["forbidden_contact"]
            self.assertEqual((witness["link"], witness["normal_w"], witness["accepted_tick"]),
                             (link, [-1., 0., 0.], SUPPORT_STEPS))
            self.assertFalse(strict_course_report_valid(tracker.report()))

    def test_landing_does_not_substitute_for_last_tread(self):
        course = Course("up", .065)
        tracker, step = self.track(course)
        for level, tread in enumerate(course.up_treads[:-1]):
            for _ in range(SUPPORT_STEPS):
                step(tread, level % 2)
        for _ in range(500):
            terms, outcome = step(LANDING, None, vx=0., x=course.truth["finish_x_m"])
        self.assertEqual((outcome, tracker.up.levels, terms["finish"]), ("incomplete_ascent", 3, 0.))

    def test_balance_exit_and_foot_impact_override_finishing_hold(self):
        course = Course("down", .05)
        for changed, expected in [({"upright": .79}, "loss_of_balance"),
                                  ({"upright": .49}, "fall"),
                                  ({"top": False}, "foot_side_collision"),
                                  ({"feet": [[1., 0., 0.], [1., course.half_width, 0.]]}, "course_exit")]:
            tracker, step = self.track(course)
            for i, tread in enumerate(course.down_treads):
                for _ in range(SUPPORT_STEPS):
                    step(tread, i % 2)
            x = course.truth["finish_x_m"]
            for _ in range(499):
                step(LANDING, None, vx=0., x=x)
            terms, reason = step(LANDING, None, vx=0., x=x, **changed)
            self.assertEqual((reason, terms["finish"], terms["hazard"]), (expected, 0., -.5))
            self.assertFalse(strict_course_report_valid(tracker.report()))

    def test_backwards_facing_only_qualifies_during_continuous_forward_motion(self):
        course = Course("down", .065)
        tracker, step = self.track(course)
        surface = course.approach_name
        for _ in range(SUPPORT_STEPS + 2):
            self.assertIsNone(step(surface, heading=-1.)[1])
            self.assertIsNone(step(surface, heading=-1., v=(-.2, 0., 0.))[1])
            self.assertIsNone(step(surface, heading=0., v=(.2, 0., 0.))[1])
        for _ in range(SUPPORT_STEPS - 1):
            self.assertIsNone(step(surface, heading=-1., v=(.2, 0., 0.))[1])
        self.assertIsNone(step(surface, heading=1., v=(.2, 0., 0.))[1])
        for _ in range(SUPPORT_STEPS - 1):
            self.assertIsNone(step(surface, heading=-1., v=(.2, 0., 0.))[1])
        terms, outcome = step(surface, heading=-1., v=(.2, 0., 0.))
        self.assertEqual((outcome, terms["hazard"], terms["finish"]), ("backward_facing", -.5, 0.))
        self.assertEqual(tracker.report()["backward_max_progressing_s"], .04)

    def test_directional_finish_requires_load_and_continuous_three_axis_stop(self):
        for kind in ("up", "down"):
            with self.subTest(kind=kind):
                course = Course(kind, .05)
                tracker, step = self.track(course)
                for i, surface in enumerate(course.up_treads or course.down_treads):
                    for _ in range(SUPPORT_STEPS):
                        step(surface, i % 2)
                destination = dict(vx=0., x=course.truth["finish_x_m"])
                for _ in range(510):
                    terms, outcome = step(LANDING, None, normal_n=1e-6, **destination)
                self.assertIsNone(outcome)
                self.assertEqual(tracker.hold_steps, 0)
                for tick in range(510):
                    v = (0., 0., .2) if tick % 10 == 5 else (0., 0., 0.)
                    terms, outcome = step(LANDING, None, v=v, **destination)
                self.assertIsNone(outcome)
                self.assertEqual(terms["finish"], 0.)
                self.assertGreaterEqual(tracker.legacy_hold_ticks, 50)
                while tracker.hold_steps < 499:
                    _, outcome = step(LANDING, None, **destination)
                    self.assertIsNone(outcome)
                terms, outcome = step(LANDING, None, **destination)
                self.assertEqual((outcome, terms["finish"]), ("complete", 4.))

    def test_skipped_treads_cannot_finish_and_failed_return_is_negative(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                course = Course(kind, .05)
                tracker, step = self.track(course)
                for _ in range(500):
                    terms, outcome = step(LANDING, None, vx=0., x=course.truth["finish_x_m"])
                self.assertEqual(outcome, "incomplete_descent" if kind == "down" else "incomplete_ascent")
                self.assertEqual(terms["finish"], 0.)
                weights = course.reward_weights
                max_progress = weights["approach"] + weights["support"]
                if kind == "continuous":
                    max_progress += weights["support"] + weights["platform"]
                for reason in (outcome, "deadline", "fall", "course_exit", "hardware_limit_exceeded"):
                    for elapsed in (0., 1., course.horizon_s):
                        worst_case = max_progress + elapsed * weights["time_s"]
                        worst_case += sum(terminal_reward(reason, elapsed, course.horizon_s).values())
                        self.assertLess(worst_case, 0.)

    def test_terminal_and_non_supporting_contacts(self):
        course = Course("down", .15, safe_finish=False)
        tracker, step = self.track(course)
        for _ in range(SUPPORT_STEPS):
            terms, outcome = step(course.down_treads[0], slip=.201)
        self.assertEqual(terms["support"], 0.)
        self.assertLess(terms["loaded_slip_m"], 0.)
        terms, outcome = step(course.down_treads[0], top=False)
        self.assertLess(terms["side_impulse_bws"], 0.)
        self.assertEqual(terms["support"], 0.)
        self.assertEqual(outcome, "foot_side_collision")
        tracker, step = self.track(course)
        last_accepted = tracker.elapsed_s
        terminal = tracker.terminate("hardware_limit_exceeded")
        self.assertEqual(tracker.elapsed_s, last_accepted)
        self.assertEqual(terminal["hazard"], -.5)
        tracker, step = self.track(course)
        terms, outcome = step(FLOOR)
        self.assertEqual(outcome, "course_exit")
        tracker, step = self.track(course)
        terms, outcome = step(course.approach_name, upright=.49)
        self.assertEqual(outcome, "fall")

    def test_archived_mujoco_reward_totals(self):
        archive = (Path(__file__).resolve().parents[2]
                   / "docs/experiments/2026-12-10-continuous-stairs/reward")
        receipt = json.loads((archive / "receipt.json").read_text())
        for name, entry in receipt.items():
            raw = (archive / name).read_bytes()
            self.assertEqual(len(raw), entry["bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])
        counts = Counter()
        sums = defaultdict(Counter)
        with gzip.open(archive / "actions.csv.gz", "rt", newline="") as source:
            for row in csv.DictReader(source):
                key = row["run_id"]
                counts[key] += 1
                self.assertEqual(int(row["action_id"]), counts[key] - 1)
                for term in WEIGHTS:
                    sums[key][term] += float(row[term])
                self.assertAlmostEqual(sum(float(row[term]) for term in WEIGHTS), float(row["action_reward"]), places=10)
        outcomes = Counter()
        with (archive / "trials.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                i = row["run_id"]
                outcomes[row["reward_outcome"]] += 1
                course = Course("continuous", float(row["rise_m"]), going_m=float(row["going_m"]))
                self.assertEqual(counts[i], int(row["actions"]))
                for k, v in sums[i].items():
                    self.assertAlmostEqual(v, float(row["total_" + k]), places=10)
                elapsed = int(row["accepted"]) * PHYSICS_DT
                term = terminal_reward(row["reward_outcome"], elapsed, course.horizon_s)
                for reward in ("finish", "unfinished", "hazard", "time_s"):
                    expected = term.get(reward, 0.) + (WEIGHTS["time_s"] * elapsed if reward == "time_s" else 0.)
                    self.assertAlmostEqual(expected, sums[i][reward], places=10)
                self.assertAlmostEqual(
                    (int(row["stable_up"]) + int(row["credited_down"])) / course.steps, sums[i]["support"]
                )
                self.assertAlmostEqual(int(row["qualified_crossing"]) * WEIGHTS["platform"], sums[i]["platform"])
        self.assertEqual(len(counts), 50)
        self.assertEqual(sum(counts.values()), 19445)
        self.assertEqual(outcomes["complete"], 16)

    def test_archived_directional_mujoco_returns(self):
        archive = (Path(__file__).resolve().parents[2]
                   / "docs/experiments/2026-12-10-stair-rl-prep/policy-comparison/reward")
        config = json.loads((archive / "config.json").read_text())
        for path, n in ((archive / "trials.csv", 360), (archive / "scalar-optics/trials.csv", 340)):
            with path.open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), n)
            for row in rows:
                kind = "up" if row["direction"] == "stairs" else "down"
                registered_step_variant = re.match(r"exp-steps(\d+)-", row["run_id"])
                steps = int(registered_step_variant[1]) if registered_step_variant else 4
                course = Course(kind, int(row["height_mm"]) / 1000., steps=steps)
                self.assertEqual({k: course.reward_weights[k] for k in config["weights"]}, config["weights"])
                self.assertEqual(course.horizon_s, config["horizon_s"])
                elapsed = float(row["scored_last_accepted_s"])
                expected = terminal_reward(row["scored"], elapsed, course.horizon_s)
                for reward in ("finish", "unfinished", "hazard", "time_s"):
                    term = expected.get(reward, 0.)
                    if reward == "time_s":
                        term += WEIGHTS["time_s"] * elapsed
                    self.assertAlmostEqual(term, float(row["sum_" + reward]), places=10)
                self.assertAlmostEqual(int(row["stable_levels"]) / course.steps * course.reward_weights["support"],
                                       float(row["sum_support"]))
                self.assertAlmostEqual(sum(float(row["sum_" + k]) for k in config["weights"]),
                                       float(row["total_return"]), places=10)


if __name__ == "__main__":
    unittest.main()
