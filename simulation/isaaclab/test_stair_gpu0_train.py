# Author: Codex
"""CPU regressions for the 288-lane PPO 50 run controller."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from simulation.isaaclab import stair_sequential_train as train
from simulation.isaaclab.stair_gpu0_status import status


def evaluation(up, down):
    return {"directions": {key: {"completion_rate": rate} for key, rate in (("up", up), ("down", down))}}


class GPU0TrainTests(unittest.TestCase):
    def test_two_consecutive_periods_with_min_then_mean_ranking(self):
        streak, best = 0, None
        for update, up, down, expected, winner in [
            (25, .90, .80, 1, 25), (50, .79, 1., 0, 25),
            (75, .80, .95, 1, 75), (100, .81, .81, 2, 100),
        ]:
            streak, best = train.select_policy(evaluation(up, down), update, streak, best)
            self.assertEqual((streak, best["update"]), (expected, winner))
        self.assertEqual(train.stop_reason(100, streak), "target_met")
        self.assertEqual(train.stop_reason(500, 2), "target_met")
        self.assertEqual(train.stop_reason(500, 1), "target_not_met")
        self.assertIsNone(train.stop_reason(475, 1))

    def test_baseline_only_once_and_never_promotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root, seed=1,
                                   source=dict(ppo50_sha256="a", fixed_sha256="b", commit="c"))
            result = dict(evaluation(1., 1.), optimizer_updates=0, course_counts={})
            with patch.object(train, "evaluate", return_value=(result, {})) as evaluate:
                for _ in range(2):
                    train.baseline(args, None, range(288), None, None)
                evaluate.assert_called_once()
            record = json.loads((root / "baseline.json").read_text())
            self.assertEqual(record["streak"], 0)
            self.assertFalse(record["counts_for_streak"])
            self.assertFalse(list(root.glob("eval-*")))

    def test_latest_and_best_links_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for update in (25, 50):
                (root / f"update-{update:06}.pt").write_text(str(update))
                train.publish_links(root, update, {"update": 25})
            self.assertEqual((root / "best.pt").read_text(), "25")
            self.assertEqual((root / "latest.pt").read_text(), "50")
            self.assertEqual(status(root)["checkpoints"]["best.pt"], "update-000025.pt")

    def test_isolate_validation_jobs(self):
        import contextlib
        import io

        for argv in (["--num-envs", "4"], ["--num-envs", "0"], ["--job", "parity"],
                     ["--job", "smoke", "--output", str(train.MAIN_RUN)]):
            with patch("sys.argv", ["train", "--ppo50-init", *argv]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as rejected:
                    train.main()
                self.assertEqual(rejected.exception.code, 2)

    def test_parent_requires_both_external_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ck = root / "update-000050.pt"
            ck.write_bytes(b"wrong data")
            with self.assertRaises(FileNotFoundError):
                train.verify_parent(ck)
            fixed = root / "fixed-000050.json"
            fixed.write_text(json.dumps(dict(checkpoint_sha256="wrong", update=50)))
            with self.assertRaises(ValueError):
                train.verify_parent(ck)
