# Author: Codex (IIC)
"""Synthetic clock, retention and unreadable-file checks for the video index."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.hardware.index_handoffs import describe, export


def handoff():
    rows = [dict(sample_ns=i*1_000_000, command="forward", step_phase="climb", speed_m_s=.5)
            for i in (95, 100, 400, 405)]
    rows[1]["write_ns"] = 100_100_000
    rows[-1].update(command="hold", step_phase="waiting", speed_m_s=0.)
    return dict(clock="monotonic_ns", times=dict(request_ns=100_000_000), samples=rows,
                clock_anchor=dict(monotonic_ns=100_000_000, unix_ns=1_700_000_000_000_000_000),
                writes=61, max_gap_ns=6_000_000, end="정지")


class HandoffIndex(unittest.TestCase):
    def test_utc_kst_gaps_and_disjoint_commands(self):
        row = describe(handoff())
        self.assertEqual(row["request_utc"], "2023-11-14T22:13:20.000+00:00")
        self.assertEqual(row["request_kst"], "2023-11-15T07:13:20.000+09:00")
        self.assertEqual(row["gaps_kst"], "2023-11-15T07:13:20.000+09:00 ~ 2023-11-15T07:13:20.300+09:00")
        self.assertEqual(row["retained_s_from_request"], "-0.005000 ~ 0.000000 | 0.300000 ~ 0.305000")
        self.assertEqual(row["command_phase_utc"].count("forward/climb"), 2)
        self.assertIn("hold/waiting 0 m/s", row["command_phase_kst"])
        self.assertEqual((row["retained_writes"], row["total_writes"], row["max_write_gap_ms"]), (1, 61, 6))

    def test_legacy_uses_only_relative_times(self):
        data = handoff()
        del data["clock_anchor"]
        data["samples"] = [dict(sample_ns=95_000_000)]
        row = describe(data)
        self.assertEqual(row["status"], "relative_only")
        self.assertFalse(any(k.endswith(("_utc", "_kst")) for k in row))
        self.assertEqual(row["command_phase_s_from_request"], "")
        self.assertEqual(row["gap_count"], 0)

    def test_reports_missing_and_corrupt_records_without_replacing_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = {"a": json.dumps(handoff()), "b": "", "c": "{", "d": json.dumps(dict(handoff(), samples=[]))}
            for label, text in records.items():
                (root/label).mkdir()
                (root/label/"handoff.json").write_text(text)
            path = root/"reports/index.csv"
            self.assertEqual(export(root, path), dict(anchored=1, empty=1, unreadable=1, no_samples=1))
            with path.open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["end"], "정지")
            self.assertEqual(next(r["request_kst"] for r in rows if r["session"] == "b"), "")
            with self.assertRaises(FileExistsError):
                export(root, path)

    def test_private_output_outside_git(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/".git").mkdir()
            with self.assertRaises(ValueError):
                export(root, root/"reports/index.csv")
            self.assertFalse((root/"reports").exists())
