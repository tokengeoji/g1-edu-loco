# Author: Codex (IIC)
"""Compare the recorder-only change against one stopped and one rejected archival replay."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for name in ("ascent-a075", "ascent-a085"):
        before = args.runs / "first-foot-approach-1210/ascent" / name
        after = args.runs / "first-foot-schema-check-1210" / name
        old_result, new_result = [json.loads((p / "result.json").read_text()) for p in (before, after)]
        for key in old_result:
            if key != "session_opened_utc":
                assert old_result[key] == new_result[key], key
        field_count = 0
        for field in ("depth_frames", "policy_steps", "commands", "physics_steps"):
            with np.load(before / (field+".npz")) as a, np.load(after / (field+".npz")) as b:
                assert a.files == b.files
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
                    field_count += 1
        for f in ("trajectory.csv", "contacts.csv", "state/samples.jsonl"):
            assert (before/f).read_bytes() == (after/f).read_bytes()
        old_meta, new_meta = [json.loads((p / "manifest.json").read_text()) for p in (before,after)]
        camera = new_result["policy_depth_sensor"]
        assert new_meta["camera"] == camera
        assert old_meta["camera"]["frames_captured"] == 0 and old_meta["frames"] > 0
        rows.append(dict(run_id=name, outcome=new_result["outcome"], identical_npz_fields=field_count,
                    identical_trajectory_contacts_and_state=True, sim_time_s=new_result["sim_time_s"],
                    old_manifest_count=old_meta["camera"]["frames_captured"],
                    new_manifest_count=new_meta["camera"]["frames_captured"], recorded_frames=new_meta["frames"],
                    final_reuses=camera["inferences_reusing_previous_exposure"],
                    last_sensor_exposure_for_capture_s=camera["last_consumed_frame_time_s"],
                    old_recorder_sha=old_meta["code_sha256"]["episode_trace.py"],
                    new_recorder_sha=new_meta["code_sha256"]["episode_trace.py"]))
    with args.output.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
