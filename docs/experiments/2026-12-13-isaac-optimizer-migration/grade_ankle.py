"""Run or grade the matched nominal material panel after one isolated ankle-reward PPO update."""
import argparse
from collections import Counter
import json
from pathlib import Path

from simulation.isaaclab.stair_course import strict_course_report_valid
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID
from simulation.isaaclab.stair_width_evaluation import isolated_rollout


def read(p):
    return json.loads(p.read_bytes())


def grade(root, *, run=False):
    train = read(root / "paired-training.json")
    result, starts = {}, []
    for arm, child in train["children"].items():
        out = root / ("frozen-" + arm)
        if run:
            out.mkdir(exist_ok=True)
            _, meta = isolated_rollout(out, Path("/workspace/stair-model"), "nominal-" + arm, 31001, "student_mean",
                                       75, Path(child["path"]), child["checkpoint_sha256"])
        else:
            job, = (out / "physical-width-evaluations").glob("*/result.json")
            meta = read(job)["metadata"]
        archive = meta["episode_archive"]
        receipt = out / "partial-traces" / archive["receipt_path"]
        rec = read(receipt)
        if (file_sha256(receipt) != archive["receipt_sha256"] or rec["checkpoint_sha256"] != child["checkpoint_sha256"]
                or rec["behavior_policy_sha256"] != child["actor_sha256"] or rec["seed"] != 31001
                or rec["gait_rule_id"] != MATERIAL_GAIT_RULE_ID or rec["policy_mode"] != "student_mean"
                or rec["reset_metadata"]["profile"] != "release" or rec["reset_metadata"]["reset_deltas"] is not None):
            raise ValueError("Unexpected frozen evaluation identity")
        contacts = analyze(receipt)
        lanes = []
        signatures = []
        for row, contact in zip(rec["lanes"], contacts, strict=True):
            supp = row["support"]
            safe = strict_course_report_valid(supp, expected_rule_id=MATERIAL_GAIT_RULE_ID)
            if (row["success"] != safe or (row["outcome"] == "complete") != safe or row["slot"] != contact["slot"]
                    or row["course_geometry"]["command_protocol"] != "operator-clock-v1"):
                raise ValueError("Unverified course, command or attempted completion")
            signatures.append((row["slot"], row["course"], row["rise_m"], row["going_m"], row["course_geometry"],
                               row["initial_state"], row["lane_world_y_m"]))
            lanes.append(dict(slot=row["slot"], kind=row["course"], rise=row["rise_m"], going=row["going_m"],
                              outcome=row["outcome"], safe=int(safe), reward=row["reward"],
                              first_reached=contact["first_stair_contact_observed"],
                              first_collision=contact["collision_on_first_stair_contact"],
                              up=supp["ascent_levels"], down=supp["descent_levels"]))
        if len({(x["kind"], x["rise"], x["going"]) for x in lanes}) != 75:
            raise ValueError("Incomplete nominal condition grid")
        starts.append(signatures)
        result[arm] = dict(checkpoint_sha256=child["checkpoint_sha256"], dataset_sha256=archive["dataset_sha256"],
                           receipt=str(receipt), receipt_sha256=archive["receipt_sha256"], lanes=lanes,
                           attempts=len(lanes), reached=sum(x["first_reached"] for x in lanes),
                           first_collision=sum(x["first_collision"] for x in lanes), safe=sum(x["safe"] for x in lanes),
                           returns_mean=sum(x["reward"] for x in lanes)/len(lanes),
                           outcomes=dict(Counter(x["outcome"] for x in lanes)))
    if starts[0] != starts[1]:
        raise ValueError("Physics initial states, course geometry or lane positions differ between arms")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    result = grade(args.root, run=args.run)
    (args.root/"paired-frozen.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, r in result.items():
        print(key, {k:v for k,v in r.items() if k not in ("lanes","receipt")})
