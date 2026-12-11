"""Build the per-course public history from the official run's sealed primary evaluations."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulation.isaaclab.stair_contact_progress import COUNTS


def build_history(run):
    manifest = json.loads((run / "training" / "manifest.json").read_text())
    if not manifest["public_weight_initialization"] or manifest["official_initialization"]["command_protocol"] != "operator-clock-v1":
        raise ValueError("Unexpected official run configuration")
    directory = run / "fixed-evaluation-metrics"
    rows = []
    for file in sorted((directory / "checkpoints").glob("*.json")):
        record = json.loads(file.read_text())
        summary = record["summary"]
        conditions = record["conditions"]
        if (summary["trials"] != 75 or len(conditions) != 75
                or record["protocol"] != "official-stair-operator-clock-release-mean-75-v1"):
            raise ValueError("Unexpected evaluation protocol or grid")
        counts = {}
        for course in ("up", "down", "continuous"):
            trials = [r for r in conditions if r["course"] == course]
            if len({(r["rise_mm"], r["going_mm"]) for r in trials}) != 25:
                raise ValueError("Wrong number of geometric conditions")
            counts[course] = dict(trials=len(trials), safe_complete=sum(r["safe_complete"] for r in trials),
                                  first_tread_or_lip=sum(r["first_surface_or_lip_collision"] for r in trials),
                                  terminal_reasons=dict(Counter(r["outcome"] for r in trials)),
                                  **{key: sum(r[key] for r in trials) for key in COUNTS})
        rows.append(dict(ppo_update=summary["ppo_update"], checkpoint_sha256=summary["checkpoint_sha256"],
                         receipt_sha256=summary["receipt_sha256"], dataset_sha256=summary["dataset_sha256"],
                         trials=75, first_tread_or_lip=summary["first_surface_or_lip_collision"],
                         safe_complete=summary["safe_complete"], courses=counts, **{key: summary[key] for key in COUNTS}))
    if not rows or len({r["ppo_update"] for r in rows}) != len(rows):
        raise ValueError("No fixed primary or ambiguous checkpoint numbering")
    return dict(experiment=run.name, seed=manifest["seed"], gait_rule_id=manifest["gait_rule_id"],
                command_protocol="operator-clock-v1", evaluations=rows)


def preserves_published_history(published, rebuilt):
    """Only the new contact columns may be added to previously published rows."""
    if len(published) > len(rebuilt):
        return False
    for old, new in zip(published, rebuilt):
        if old == new:
            continue
        comparable = {k: v for k, v in new.items() if k not in COUNTS or k in old}
        comparable["courses"] = {
            course: {k: v for k, v in row.items() if k not in COUNTS or k in old["courses"].get(course, {})}
            for course, row in new["courses"].items()
        }
        if old != comparable:
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(build_history(parser.parse_args().run), indent=2))
