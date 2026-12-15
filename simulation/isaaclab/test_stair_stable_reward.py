# Author: Codex (IIC)
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import unittest

from simulation.isaaclab.stair_course import Contact, Course
from simulation.isaaclab.stair_stable_reward import StableContactResponse, StableProgress, SupportWindow
from simulation.isaaclab.stair_stable_train import HEIGHTS, KINDS, make_panel, promotion


class StableSupportTest(unittest.TestCase):
    def test_online_matches_offline_for_every_archived_bout(self):
        root = Path(__file__).resolve().parents[2]/"docs/experiments/2026-12-13-stable-step"
        bouts = defaultdict(SupportWindow)
        passed = set()
        with gzip.open(root/"support-ticks.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                key = (r["policy"], int(r["slot"]), r["surface"], int(r["foot"]))
                if bouts[key].update(float(r["vertical_load_bw"]) >= .35 and float(r["interior_margin_mm"]) >= 15,
                                     float(r["tangent_m_s"]), float(r["top_load_share"]) >= .5):
                    passed.add(key)
        results = json.loads((root/"speed-replay.json").read_text())
        expected = {(r["policy"],r["slot"],r["surface"],r["foot"]) for r in results["events"] if r["passed"]["mean060_5mm"]}
        self.assertEqual(passed, expected)
        self.assertEqual(results["summary"]["followed"]["passes"]["mean060_5mm"], 30)

    def test_exact_dwell_distance_and_short_spike(self):
        w = SupportWindow()
        for _ in range(74):
            self.assertFalse(w.update(True, .02, True))
        self.assertTrue(w.update(True, .1, True))
        w.clear()
        for _ in range(150):
            self.assertFalse(w.update(True, .04, True))  # 6 mm each window
        w.clear()
        for _ in range(74):
            w.update(True, .002, True)
        self.assertFalse(w.update(False, 0., False))
        self.assertFalse(w.update(True, .002, True))

    def test_no_return_or_skip_credit(self):
        c = Course("down", .05, steps=2, going_m=.25)
        c.collider_geometry = {"lane_world_y_m": 8.}
        p = StableProgress(c, 100.)
        def contact(index, foot):
            surf = c.down_treads[index]
            left, right = p.bounds[surf]
            return [Contact(surf,foot,70.,.01,True,((left+right)/2,8.,0.),(0.,0.,1.),0.)]
        for i, foot, gain in ((1,0,0),(0,1,1),(0,0,0),(1,1,0),(1,0,1),(1,0,0)):
            self.assertEqual(sum(p.observe(contact(i,foot), False) for _ in range(100)), gain)

    def test_bounded_training_impulse(self):
        def side(force):
            return [Contact("iic_tread_1",0,force,0.,False,(0.,0.,0.),(.436,0.,.9),0.)]
        guard = StableContactResponse(200, 20)
        deferred, _ = guard.observe_tick(1,side(1000.),False,None,None)
        self.assertFalse(deferred)
        self.assertEqual(guard.delta_impulse, 0.)
        guard = StableContactResponse(200, 20)
        self.assertTrue(guard.observe_tick(1,side(10.),False,None,None)[0])
        self.assertGreater(guard.delta_impulse, 0.)
        self.assertFalse(guard.observe_tick(2,side(1000.),False,None,None)[0])
        self.assertLess(guard.delta_impulse, .4)
        self.assertIsNotNone(guard.strict_witness)

    def test_stage_promotion_and_long_geometry(self):
        good = dict(first_step_rate=.8, fraction_steps=.65, safe_rate=.4)
        scores = {k:good.copy() for k in KINDS}
        self.assertEqual(promotion(scores,0,0),(0,1))
        self.assertEqual(promotion(scores,0,1),(1,0))
        scores["down"]["safe_rate"] = .39
        self.assertEqual(promotion(scores,0,1),(0,0))
        for stage, rise in enumerate(HEIGHTS):
            train = make_panel("train",stage,75,0)
            self.assertEqual({c.kind for c in train if c.steps==12},{"down","up"})
            self.assertEqual(max(c.rise_m for c in train),rise)
            self.assertEqual(len(make_panel("promotion",stage,75,0)),75)
            fixed = make_panel("fixed",stage,75,0)
            self.assertTrue(all(c.steps==4 and c.stable_support for c in fixed))
            self.assertEqual(len({(c.kind, c.rise_m, c.going_m) for c in fixed}), 75)
