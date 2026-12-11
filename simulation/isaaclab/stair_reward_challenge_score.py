# Author: Codex (IIC)
"""Compare physical diagnostic actions and archived slips/skips against both reward contracts."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_first_step_credit import first_step_credit, toe_positions
from simulation.isaaclab.stair_slip_replay import slip_regrade


def score(receipt_path, toe_local_m):
    meta = json.loads(receipt_path.read_text())
    file = receipt_path.parent / meta["dataset"]["path"]
    with file.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != meta["dataset"]["sha256"]:
            raise ValueError("Diagnostic data changed")
    safe = slip_regrade(receipt_path)
    with np.load(file, allow_pickle=False) as data:
        names = ("physics_slot", "physics_accepted_tick", "physics_foot_surface_load", "physics_foot_pose",
                 "physics_torso_pose", "physics_forbidden_normal_n", "physics_route_exit",
                 "action_slot", "action_reward_terms")
        columns = {name: data[name] for name in names}
    out = []
    for lane, grade in zip(meta["lanes"], safe["lanes"], strict=True):
        slot = lane["slot"]
        selected = columns["physics_slot"] == slot
        def physical(name):
            return columns["physics_" + name][selected]
        ticks, poses, loads = physical("accepted_tick"), physical("foot_pose"), physical("foot_surface_load")
        blocked = (physical("forbidden_normal_n") > 0) | physical("route_exit")
        slip = grade["slip_violation"]
        if slip:
            blocked |= ticks >= slip["accepted_tick"]
        if lane["outcome"] not in ("complete", "collector_cut") and lane.get("rejected_candidate") is None:
            blocked[-1:] = True
        credit = first_step_credit(lane["course_geometry"], ticks, poses, loads, meta["surface_names"],
                                   lane["support"]["support_threshold_n"], toe_local_m, forbidden=blocked)
        toes = toe_positions(poses, toe_local_m)
        settled = (ticks >= 451) & (ticks <= 500)
        walking = ticks > 500
        base = np.median(toes[settled], axis=0) if settled.any() else None
        reward = columns["action_reward_terms"][columns["action_slot"] == slot].sum(axis=0)
        by_name = dict(zip(meta["reward_names"], reward.tolist()))
        tread = [i for i,n in enumerate(meta["surface_names"]) if "tread_" in n]
        contact = np.argwhere(loads[:,:,tread,0] > 0)
        first = None
        if len(contact):
            t, foot, sid = map(int, contact[0])
            first = dict(tick=int(ticks[t]), foot=("left","right")[foot], surface=meta["surface_names"][tread[sid]])
        peak = None
        cycles = None
        if base is not None and walking.any():
            height = toes[walking,:,2] - base[:,2]
            peak = height.max(axis=0).tolist()
            above = height >= .02
            cycles = (above & ~np.vstack([np.zeros((1,2), bool), above[:-1]])).sum(axis=0).tolist()
        out.append(dict(slot=slot, profile=lane["behavior_provenance"].get("scripted_control","policy"),
                        course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"], outcome=lane["outcome"],
                        safe_complete=grade["safe_complete"], slip_violation=slip,
                        total_loaded_path_m=grade["slip_total_loaded_path_m"],
                        original_reward=float(reward.sum()), reward_terms=by_name, first_step_credit=credit,
                        toe_peak_rise_m=peak, toe_lift_counts_20mm=cycles, accepted_s=int(ticks[-1])*.002,
                        torso_progress_m=float(physical("torso_pose")[-1,0]-lane["initial_state"]["torso_pose"][0]),
                        first_stair_contact=first))
    return dict(receipt=str(receipt_path), dataset_sha256=meta["dataset"]["sha256"],
                checkpoint_sha256=meta["checkpoint_sha256"], seed=meta["seed"], lanes=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--toe-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    toe = json.loads(args.toe_manifest.read_text())
    result = score(args.receipt, np.asarray(toe["toe_local_m"] if "toe_local_m" in toe else toe["toe_landmarks_foot_local_m"]))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
