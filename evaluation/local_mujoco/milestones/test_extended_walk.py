"""Extra landing checks must leave the fixed and independent decisions separate."""
import json
import tempfile
import unittest
from pathlib import Path

from extended_walk import select


class ExtendedSelection(unittest.TestCase):
    def test_measured_distance_only(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            base = dict(distance=.998, contact=False, geometry=True, landing=False)
            examples = [base, dict(base, distance=1.), dict(base, landing=True),
                        dict(base, geometry=False), dict(base, contact=True),
                        dict(base, distance=None), dict(base, distance=.804),
                        dict(base, landing=True, distance=1.000064),
                        dict(base, landing=True, distance=1.001, contact=True)]
            trials = [{'id':str(i)} for i in range(len(examples))]
            (p/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in trials))
            (p/'support_geometry.json').write_text(json.dumps(
                {'episodes':{str(i):e for i,e in enumerate(examples)}}))
            (p/'vertical_faces.json').write_text(json.dumps(
                {'episodes':{'1':{'reason':'distance'}, '2':{'reason':'contact'}}}))
            self.assertEqual(set(select(p)), {'1'})
            self.assertEqual(set(select(p, geometry=True)), {'0', '6'})
            self.assertEqual(set(select(p, confirmed=True)), {'7'})
            self.assertEqual(set(select(p)), {'1'})
