# Author: Codex (IIC)
"""Replay representative successful and guarded descent trials without the full trace."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traced", type=Path, help="formal descent stage directory")
    parser.add_argument("output", type=Path, help="new directory for untraced output and receipts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = []
    for mm, expected in ((50, "landing_stabilized"), (150, "hardware_limit_exceeded")):
        name = f"down-h{mm:03d}-s1000"
        before = args.traced / name
        after = args.output / name
        meta = json.loads((before / "manifest.json").read_text())
        command = list(meta["argv"])
        command.remove("--full-trace")
        command[command.index("--output")+1] = str(after)
        subprocess.run([sys.executable, *command], check=True, stdout=subprocess.DEVNULL)
        by_hash = {}
        for key in ("trajectory.csv", "state/samples.jsonl", "depth_approach.png", "depth_last8.png"):
            left, right = digest(before / key), digest(after / key)
            if left != right:
                raise ValueError(f"{name}: {key} differs")
            by_hash[key] = left
        arrays = []
        for key in ("depth_approach.npz", "depth_last8.npz"):
            with np.load(before / key) as left, np.load(after / key) as right:
                assert left.files == right.files
                for field in left:
                    np.testing.assert_array_equal(left[field], right[field])
                    arrays.append(f"{key}:{field}")
        on, off = (json.loads((path / "result.json").read_text()) for path in (before, after))
        assert on.pop("trace_status") == "COMPLETE"
        for row in (on, off):
            row.pop("session_opened_utc")
        assert on == off and off["outcome"] == expected
        report.append(dict(run_id=name, outcome=expected, stop_s=off["sim_time_s"],
                           command=command, matched_result_keys=sorted(off), matched_arrays=arrays,
                           matching_file_sha256=by_hash))
    (args.output / "logging.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
