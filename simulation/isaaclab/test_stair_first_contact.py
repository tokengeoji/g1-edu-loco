# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_first_contact import classify_first_contact, first_stair_contact_records
from simulation.isaaclab.stair_contact_progress import add_ordered_support, review_history
from simulation.isaaclab.stair_vision_metrics import contact_order


class FirstContactTests(unittest.TestCase):
    names = ["iic_tread_1", "iic_tread_2", "iic_upper_approach", "iic_floor"]
    links = ["left_ankle_roll_link", "right_ankle_roll_link", "right_knee_link"]

    def test_raw_rewards_first_contact_includes_lip_witness_and_same_tick_tread(self):
        lane = dict(course="down", course_geometry=dict(surface_names=self.names, geometry=dict(start_x_m=.85)))
        ticks = np.array([1, 2, 3, 4, 4, 5])
        sensors = np.array([1, 1, 1, 0, 1, 2])
        surfaces = np.array([2, 2, 2, 0, 2, 1])
        # Departure-platform top, distant side, and zero force near the edge precede the actual encounter.
        points = np.zeros((6, 8))
        points[:,0] = [100., 10., 0., 100., 15., 40.]
        points[:,1] = [.85, .50, .85, .85, .85, 1.]
        points[:,6] = [1., 0., 0., 1., 0., 1.]
        events = first_stair_contact_records(lane, self.names, self.links, ticks, sensors, surfaces, points)
        self.assertEqual(len(events), 2)
        self.assertEqual({e["tick"] for e in events}, {4})
        first = min(events, key=contact_order)
        self.assertEqual((first["surface"], first["kind"], first["link"]), ("iic_upper_approach", "side", self.links[1]))

    def classify(self, events, collision=None, levels=0):
        ticks = np.asarray([r[0] for r in events], dtype=int)
        sensors = np.asarray([r[1] for r in events], dtype=int)
        surfaces = np.asarray([r[2] for r in events], dtype=int)
        points = np.asarray([[5., .85, 0., .2, 0., 0., r[3], 0.] for r in events]).reshape(-1,8)
        guard = None
        reason = "loaded_foot_slip"
        if collision is not None:
            i = collision
            reason = "foot_side_collision" if sensors[i] < 2 else "body_collision"
            guard = dict(cause=reason, accepted_tick=int(ticks[i]), surface=self.names[surfaces[i]],
                         link=self.links[sensors[i]], normal_n=5.,point_w=points[i,1:4].tolist(),
                         normal_w=points[i,4:7].tolist())
        lane = dict(slot=0, course="down", course_geometry=dict(surface_names=self.names,
                    geometry=dict(start_x_m=.85)), accepted_ticks=int(ticks.max(initial=1)),
                    outcome=reason, support=dict(forbidden_contact=guard,ascent_levels=0,
                                                descent_levels=levels))
        new = classify_first_contact(lane, self.names, self.links, ticks, sensors, surfaces, points)
        old = dict(first_surface_or_lip_collision=int(collision is not None and surfaces[collision] in (0,2)))
        return add_ordered_support(lane,old,new)

    def test_failure_before_first_contact_or_missing_ordered_support(self):
        row = self.classify([(5,1,2,1.)])
        self.assertIsNone(row["first_stair_contact_tick"])
        self.assertEqual(row["collision_on_first_stair_contact"],0)
        self.assertEqual(row["ordered_first_support_clear"],0)
        self.assertEqual(self.classify([(5,0,0,1.)],levels=1)["ordered_first_support_clear"],1)

    def test_second_tread_first_and_simultaneous_top_and_side(self):
        contacts = [(5,0,1,1.),(5,1,1,.1)]
        for events, index in ((contacts,1),(contacts[::-1],0)):
            row = self.classify(events,index)
            self.assertEqual(row["collision_on_first_stair_contact"],1)
            self.assertEqual(row["collision_on_first_stair_contact_later_treads_only"],1)
            self.assertEqual(row["ordered_first_support_clear"],0)
        row = self.classify([(5,0,0,1.),(5,1,1,.1)],1)
        self.assertEqual(row["collision_on_first_stair_contact"],1)
        self.assertEqual(row["collision_on_first_stair_contact_later_treads_only"],0)

    def test_lip_after_an_earlier_top_is_distinct_and_nonfoot_lip_counts(self):
        earlier = self.classify([(3,0,0,1.), (5,1,2,.3)],1,levels=1)
        self.assertEqual(earlier["first_stair_contact_tick"],3)
        self.assertEqual(earlier["collision_on_first_stair_contact"],0)
        self.assertEqual(earlier["ordered_first_support_clear"],0)
        nonfoot = self.classify([(1,1,2,1.),(7,2,2,1.)],1)
        self.assertEqual(nonfoot["collision_on_first_stair_contact"],1)

    def test_migration_replays_best_without_issuing_the_same_review_twice(self):
        def row(update,n):
            return dict(ppo_update=update,checkpoint_sha256=str(update),trials=75, safe_complete=0,
                        ordered_first_support_clear=n,ordered_levels=2*n)
        history=[row(0,10),row(5,15),row(55,12),row(80,14)]
        state,alert=review_history(history,dict(last_review_update=80))
        self.assertFalse(alert)
        self.assertEqual((state["best"],state["last_improved_update"]),([0,15,30],5))
        self.assertEqual(state["last_review_update"],80)
        _,alert=review_history(history+[row(105,14)],state)
        self.assertTrue(alert)
