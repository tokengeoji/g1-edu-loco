# Author: Codex (IIC)
"""Verify matched starts, classify first-tread foot and compare the frozen reward."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "lead-foot"))
from analyze import analyze as first_foot, MODEL_FILE

SOURCES = {"uphold": "landing-hold-1210/hold", "down": "stair-descent-1210/descent",
           "down60": "stair-descent-expanded-1210/expanded", "expanded": "stair-descent-expanded-1210/expanded"}
COMPONENTS = ("support", "finish", "unfinished", "hazard", "side_impulse_bws", "loaded_slip_m",
              "support_ankle_risk_s", "over_bodyweight_s")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("reward_replay", type=Path, help="full corrected scorer output directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = json.loads(MODEL_FILE.read_text())
    ref = {r["run_id"]: r for r in csv.DictReader((HERE.parent / "trials.csv").open())}
    score = {r["run_id"]: r for r in csv.DictReader((args.reward_replay / "trials.csv").open())}
    groups = {"uphold": "stair-optics-scalar-1210/uphold", "down": "stair-optics-scalar-1210/down",
              "down60": "stair-optics-scalar-1210/down60", "expanded": "stair-optics-ext-1210/expanded"}
    checked = set()
    outputs = []
    for group in groups:
        corrected_root = args.runs / groups[group]
        for path in sorted(corrected_root.glob("*/result.json")):
            corrected = path.parent
            rid = corrected.name
            old = args.runs / SOURCES[group] / rid
            if rid not in score or rid in checked:
                raise ValueError(f"unmatched or repeated {rid}")
            checked.add(rid)
            a,b = (json.loads((d/"manifest.json").read_text()) for d in (old, corrected))
            for key in ("seed", "initial_qpos", "initial_qvel", "initial_y_m", "initial_knee_offset_rad",
                        "command_start_s", "forward_m_s", "gravity_m_s2", "model_sha256", "xml_sha256",
                        "physics_dt_s", "policy_dt_s", "landing_hold_s", "duration_limit_s"):
                if a[key] != b[key]:
                    raise ValueError(f"{rid}: mismatch in {key}")
            course = json.loads(path.read_text())["course"]
            assert course == json.loads((old/"result.json").read_text())["course"]
            h,s = ref[rid], score[rid]
            feet = [first_foot(d, group, model) for d in (old, corrected)]
            row = dict(run_id=rid, group=group, direction=course["terrain"], height_mm=s["height_mm"],
                       steps=course["step_count"], going_m=course["going_m"], approach_m=course["start_x_m"],
                       vx_m_s=a["forward_m_s"], seed=a["seed"], initial_y_m=a["initial_y_m"],
                       old_first_forward=feet[0]["forward_50mm_foot"], scalar_first_forward=feet[1]["forward_50mm_foot"],
                       old_first_tread=feet[0]["tread_touch_foot"], scalar_first_tread=feet[1]["tread_touch_foot"],
                       old_score_outcome=h["scored"], scalar_score_outcome=s["scored"],
                       old_stable_levels=h["stable_levels"], scalar_stable_levels=s["stable_levels"],
                       old_return=h["total_return"], scalar_return=s["total_return"],
                       delta_return=float(s["total_return"])-float(h["total_return"]))
            row.update({f"delta_{c}":float(s[f"sum_{c}"])-float(h[f"sum_{c}"]) for c in COMPONENTS})
            outputs.append(row)
    assert checked == score.keys()
    with (args.output/"pairs.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=outputs[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)
    archive = args.reward_replay / "actions.csv.gz"
    cfg = json.loads((HERE.parent/"config.json").read_text())
    totals = {k: 0. for k in score}
    counts = {k: 0 for k in score}
    samples = {"hold-h050-s1004", "down-h100-s1000", "down-h100-s1001", "down-h060-s1002", "exp-approach60-h150-s1002"}
    with gzip.open(archive,"rt") as inp, (args.output/"action-examples.csv").open("x",newline="") as out:
        r = csv.DictReader(inp)
        w = csv.DictWriter(out, fieldnames=r.fieldnames, lineterminator="\n")
        w.writeheader()
        for row in r:
            rid = row["run_id"]
            assert counts[rid] == int(row["action_id"])
            counts[rid] += 1
            total = float(row["action_reward"])
            assert np.isclose(sum(float(row[k]) for k in cfg["weights"]), total, rtol=1e-8, atol=1e-9)
            totals[rid] += total
            if rid in samples and (float(row["support"]) or float(row["finish"]) or float(row["unfinished"])):
                w.writerow(row)
    error = max(abs(totals[k]-float(score[k]["total_return"])) for k in score)
    assert all(counts[k] == int(score[k]["terminal_action"])+1 for k in score) and error < 1e-7
    receipt = dict(episodes=len(score), action_rows=sum(counts.values()), action_sum_roundoff_max=error,
                   archive=str(archive), bytes=archive.stat().st_size, sha256=sha(archive),
                   reward_config_sha256=sha(HERE.parent/"config.json"), scorer_sha256=sha(HERE.parent/"score.py"),
                   score_table_sha256=sha(args.reward_replay/"trials.csv"),
                   pair_table_sha256=sha(args.output/"pairs.csv"), example_run_ids=sorted(samples & checked))
    (args.output/"actions-archive.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()
