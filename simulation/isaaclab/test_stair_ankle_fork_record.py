import unittest

from simulation.isaaclab import stair_ankle_fork_record as m
from simulation.isaaclab.stair_round2_launch import ROUND2


class AnkleForkRecordTest(unittest.TestCase):
    def setUp(self):
        self.parent = dict(gait_rule_id=m.GAIT, course_source=m.COURSE, course_sha256=m.PREVIOUS,
                           slip_source_sha256=m.SLIP, slip_rule_id="per-foot-loaded-slip-500hz-material-displacement-v2",
                           contact_motion_sha256=m.CONTACT)
        self.kw = dict(run=m.ANKLE, environment=m.training_environment(m.ANKLE), parent_sha=m.PARENT_SHA256,
                       course_source_sha=m.INTEGRATED)

    def test_only_integrated_course_source_changes(self):
        out = m.child_gait_record(self.parent, **self.kw)
        self.assertEqual(out, dict(self.parent,course_sha256=m.INTEGRATED))
        self.assertEqual(self.parent["course_sha256"],m.PREVIOUS)

    def test_unconsented_profiles_and_modified_safety_ledger_refused(self):
        for key in self.parent:
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.child_gait_record(dict(self.parent,**{key:"wrong"}),**self.kw)
        for changes in ({"run":ROUND2},{"parent_sha":"wrong"},{"course_source_sha":"wrong"},
                        {"environment":m.training_environment(ROUND2)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                m.child_gait_record(self.parent,**(self.kw|changes))
