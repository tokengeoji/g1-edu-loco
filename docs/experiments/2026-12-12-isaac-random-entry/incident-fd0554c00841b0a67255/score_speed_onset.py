# Author: Codex (IIC)
"""Regrade the two immutable launch-speed panels from the patched evaluation checkout."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np

from simulation.isaaclab.stair_entry_evaluation_score import grade
from simulation.isaaclab.stair_soft_start_eval import launch_gain


def summary(cells):
    reached = sum(c["first_stair_observed"] for c in cells)
    hits = sum(c["first_collision"] for c in cells)
    return dict(attempts=len(cells), reached=reached, first_collisions=hits,
                first_collisions_per_reached=hits / reached if reached else None,
                stable_first=sum(c["stable_first_support"] for c in cells),
                safe=sum(c["safe_complete"] for c in cells), precontact_slips=sum(c["precontact_slip"] for c in cells),
                terminal_causes=dict(Counter(c["outcome"] for c in cells)), median_return=median(c["reward"] for c in cells))


def grade_panel(folder):
    cells, source = grade(folder)
    receipt = Path(source["receipt"])
    manifest = json.loads(receipt.read_text())
    with np.load(receipt.parent / manifest["dataset"]["path"], allow_pickle=False) as a:
        tick = a["action_episode_tick"]
        nominal = a["action_requested_command"][:, 0]
        delivered = a["action_command"][:, 0]
        # In this phase v3 forwards observed approaches directly and caps optically clear flat approaches at .35.
        applicable = np.isin(a["action_entry_reason"], (b"observed_approach", b"clear_flat_corridor"))
        changing = applicable & (tick >= 500) & (tick < 750)
        gains = np.ones(len(tick), dtype=np.float32)
        if folder.name == "first-forward-ramp-eval":
            gains[changing] = np.array([launch_gain(t) for t in tick[changing]], dtype=np.float32)
        expected = np.where(a["action_entry_reason"] == b"clear_flat_corridor", np.minimum(nominal, .35), nominal) * gains
        if not changing.any() or not np.allclose(delivered[applicable], expected[applicable], rtol=0, atol=1e-7):
            raise ValueError("Applied launch or later flat-approach commands disagree with the control arm")
        launch = dict(in_window_approach_decisions=int(changing.sum()), total_approach_decisions=int(applicable.sum()),
                      max_applied_vx_error_m_s=float(abs(delivered[applicable]-expected[applicable]).max()))
    for c in cells:
        c["precontact_slip"] = c["outcome"] == "loaded_foot_slip" and not c["first_stair_observed"]
    return cells, dict(source={k:source[k] for k in ("arm","update","seed","rollout","optimizer_steps","checkpoint_sha256",
                        "actor_sha256","receipt","receipt_sha256","dataset_sha256")}, applied_launch_verification=launch,
                       overall=summary(cells), by_course={k:summary([c for c in cells if c["course"] == k])
                                                        for k in ("up","down","continuous")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    arms, panels = {}, {}
    for name in ("random-speed-entry-v3","first-forward-ramp-eval"):
        arms[name], panels[name] = grade_panel(args.run/name)
    a,b = arms.values()
    pairs = list(zip(a,b,strict=True))
    for left,right in pairs:
        if any(left[k]!=right[k] for k in ("slot","rise_m","going_m","course")):
            raise ValueError("Unpaired condition identity")
    src1,src2=(p["source"] for p in panels.values())
    if any(src1[k]!=src2[k] for k in ("checkpoint_sha256","seed","update","actor_sha256","rollout","optimizer_steps")):
        raise ValueError("Different experiment initialization")
    common = [(x,y) for x,y in pairs if x["first_stair_observed"] and y["first_stair_observed"]]
    matched = {k:sum(x[k] == y[k] for x,y in pairs)
               for k in ("initial_body_sha256","initial_depth_sha256","initial_physics_sha256","config_sha256")}
    transitions = {}
    for key,group in (("precontact_slip",pairs),("first_collision",common),("safe_complete",pairs)):
        transitions[key]=dict(comparable=len(group),new=sum(not x[key] and y[key] for x,y in group),
                              removed=sum(x[key] and not y[key] for x,y in group))
    fields = ("first_stair_observed","first_collision","first_contact_tick","first_surfaces","stable_first_support",
              "precontact_slip","slip_foot","slip_tick","safe_complete","outcome","reward")
    study = dict(panels=panels, matched=matched, paired_changes=transitions,
                 paired_cells=[dict(slot=x["slot"],course=x["course"],rise_m=x["rise_m"],going_m=x["going_m"],
                                    control={k:x[k] for k in fields},ramp={k:y[k] for k in fields}) for x,y in pairs])
    args.output.write_text(json.dumps(study,indent=2,allow_nan=False) + "\n")
    print({name: panel["overall"] for name,panel in panels.items()}, matched, flush=True)


if __name__ == "__main__":
    main()
