import unittest
from refinement_report import geometry_counts


class NoSafeTrialsTest(unittest.TestCase):
    def test_empty_counter_requires_zero_safe(self):
        counts={'UP':{'counts':[100,21,4]},'DOWN':{'counts':[100,53,0]}}
        extra={'UP':dict(tested=4,confirmed=4),'DOWN':{}}
        out=geometry_counts(extra,counts)
        self.assertEqual(out['DOWN']['tested'],0)
        self.assertEqual(out['DOWN']['confirmed'],0)
        self.assertEqual(extra['DOWN'],{})
        counts['DOWN']['counts'][2]=1
        with self.assertRaises(ValueError):
            geometry_counts(extra,counts)

    def test_missing_direction_and_partial_records_fail(self):
        counts={k:{'counts':[100,53,0]}for k in ('UP','DOWN')}
        with self.assertRaises(KeyError):
            geometry_counts({'UP':{}},counts)
        for incomplete in [{'tested':0},{'tested':0,'confirmed':1}]:
            with self.assertRaises(ValueError):
                geometry_counts({'UP':incomplete,'DOWN':{}},counts)
