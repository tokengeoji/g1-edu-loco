"""Verify frozen nominal and command-curriculum panels are free of training-only grace/rewards."""
import argparse
import json
from pathlib import Path

from simulation.isaaclab.stair_course import strict_course_report_valid
from simulation.isaaclab.stair_dense_audit import digest
from simulation.isaaclab.stair_first_contact import analyze


def audit(run, output):
    base = run/"training/partial-traces/all-rollouts"
    current = json.loads(output.read_text()) if output.exists() else {}
    for receipt in base.glob("*/receipt.json"):
        m = json.loads(receipt.read_text())
        ident = m["run_id"]
        if (not ident.startswith(run.name+"/") or m["policy_mode"]!="student_mean" or len(m["lanes"])!=75
                or "confirmation" in ident or ident in current):
            continue
        name = ident.split("/",1)[1]
        if not (name.startswith("update-") and name.endswith("-primary")
                or name.startswith("random-speed-entry-v5-")):
            continue
        assert digest(receipt) == receipt.parent.name
        assert not {"first_lip_response_cost","contact_response_s","swing-clearance-v1","heel-past-lip-v1"}.intersection(m["reward_names"])
        assert all("training_contact_profile" not in lane["support"] for lane in m["lanes"])
        rows = analyze(receipt)
        complete = []
        for lane in m["lanes"]:
            if lane["outcome"] == "complete":
                assert strict_course_report_valid(lane["support"])
                complete.append(lane["slot"])
        current[ident]=dict(receipt=str(receipt), receipt_sha256=receipt.parent.name, dataset_sha256=m["dataset"]["sha256"],
                            checkpoint_sha256=m["checkpoint_sha256"], checked_slots=len(rows),
                            strict_first_contact_collisions=sum(r["collision_on_first_stair_contact"] for r in rows),
                            safe_slots=complete, training_terms_present=False, training_guard_present=False)
    output.write_text(json.dumps(current,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    audit(a.run,a.output)
