# Author: Codex (IIC)
"""Screen a fixed two-foot warning against sealed v3 trajectories without changing those trajectories."""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_command import ASCENT_SWEEP_EVAL
from simulation.isaaclab.stair_entry_evaluation_score import grade
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_entry_sweep_evaluation import SweepEntryReadiness
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_policy import load_config
from simulation.isaaclab.stair_random_command import relative_ankle_poses


def replay(lane_cell):
    lane, cell = lane_cell
    slot = lane["slot"]
    assert cell["slot"] == slot
    candidate, base = SweepEntryReadiness(1, camera), OrdinalStairEntryReadiness(1, camera)
    physics = data["physics_slot"] == slot
    ticks = data["physics_accepted_tick"][physics]
    assert np.array_equal(ticks, np.arange(1, len(ticks) + 1))
    initial = lane["initial_state"]
    torso = np.concatenate((np.float32([initial["torso_pose"]]), data["physics_torso_pose"][physics]))
    feet = np.concatenate((np.float32([initial["foot_pose"]]), data["physics_foot_pose"][physics]))
    local = relative_ankle_poses(dict(torso_pose=torch.from_numpy(torso), foot_pose=torch.from_numpy(feet)))
    exposures = np.flatnonzero(data["depth_slot"] == slot)
    exposure = 0
    first = cell["first_contact_tick"]
    warnings = []
    for j in np.flatnonzero(data["action_slot"] == slot):
        tick = int(data["action_episode_tick"][j])
        if first is not None and tick >= first:
            break
        while exposure < len(exposures):
            n = exposures[exposure]
            t = int(data["depth_exposure_tick"][n])
            if t > tick:
                break
            for gate in (candidate, base):
                gate.capture(t, data["depth_raw_axial_m"][n:n+1], torso[t:t+1, 3:], local[t:t+1])
            exposure += 1
        args = tick, data["action_requested_command"][j:j+1], data["action_observed_gravity"][j:j+1], data["action_observed_angular"][j:j+1], local[tick:tick+1]
        previous = candidate.sweep[0].previous_flags.copy()
        given = candidate.command(*args)[0]
        reference = base.command(*args)[0]
        np.testing.assert_allclose(reference, data["action_command"][j], rtol=0., atol=2.e-6)
        assert base.last[0]["phase"] == data["action_entry_phase"][j].decode()
        np.testing.assert_array_equal(reference[1:], given[1:])
        sides = previous & candidate.sweep[0].previous_flags
        for side in np.flatnonzero(sides):
            warnings.append(dict(tick=tick, side=("left","right")[side], changes_forward=bool(reference[0] > 0. and given[0] == 0.),
                                 lead_ms=None if first is None else 2*(first-tick)))
        if reference[0] != given[0]:
            assert sides.any() and candidate.last[0]["reason"].startswith("sweeping_")
    guard = lane["support"].get("forbidden_contact")
    side = guard["link"].split("_")[0] if cell["first_collision"] else None
    return dict(slot=slot, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                first_tick=first, first_collision=cell["first_collision"], first_surface=cell["first_surfaces"],
                impact_foot=side, stable_first=cell["stable_first_support"], safe_complete=lane["success"], warnings=warnings)


def summarize(rows):
    hits = [r for r in rows if r["first_collision"]]
    supported = [r for r in rows if r["stable_first"]]
    def timely(row, changing):
        return [w for w in row["warnings"] if w["side"] == row["impact_foot"] and 20 <= w["lead_ms"] <= 200
                and w["changes_forward"] == changing]
    def changes(row):
        return [w for w in row["warnings"] if w["changes_forward"]]
    increment = [(r["slot"], timely(r, True)) for r in hits if timely(r, True)]
    return dict(attempts=len(rows), first_collisions=len(hits), successful_first_supports=len(supported),
                added_hold_before_first_contact_or_end=sum(bool(changes(r)) for r in rows),
                successful_first_supports_with_added_hold=sum(bool(changes(r)) for r in supported),
                same_impact_foot_new_warning_20_to_200ms=len(increment),
                same_impact_foot_warning_during_existing_hold_20_to_200ms=sum(bool(timely(r,False)) for r in hits),
                added_same_foot_warning_lead_ms_by_slot={slot: max(w["lead_ms"] for w in ws) for slot,ws in increment})


def compare_frozen(base_dir, candidate_dir):
    paired, sources = [], {}
    streams = []
    for key, directory in (("v3", base_dir), ("sweep", candidate_dir)):
        cells, src = grade(directory, fingerprint_actions=True)
        assert src["optimizer_steps"] == 0
        sources[key] = {k:src[k] for k in ("arm","update","seed","rollout","receipt","receipt_sha256","dataset_sha256","checkpoint_sha256","actor_sha256")}
        receipt = Path(src["receipt"])
        manifest = json.loads(receipt.read_text())
        with np.load(receipt.parent / manifest["dataset"]["path"], allow_pickle=False) as raw:
            streams.append({k: raw["action_"+k] for k in ("slot","episode_tick","entry_reason","raw_action","command",
                                                           "requested_command","depth_history_sha256")})
        if key == "v3":
            reference = cells
    assert sources["sweep"]["arm"] == ASCENT_SWEEP_EVAL and sources["v3"]["arm"] == "random-speed-entry-v3"
    assert all(sources["sweep"][k]==sources["v3"][k] for k in ("seed","rollout","checkpoint_sha256","actor_sha256","update"))
    for old, new in zip(reference, cells, strict=True):
        assert all(old[k]==new[k] for k in ("slot","initial_physics_sha256","config_sha256","initial_body_sha256"))
        a, b = [{k:v[s["slot"]==old["slot"]] for k,v in s.items()} for s in streams]
        n = min(len(a["episode_tick"]), len(b["episode_tick"]))
        assert np.array_equal(a["requested_command"][:n], b["requested_command"][:n])
        vetoes = np.char.startswith(b["entry_reason"], b"sweeping_")
        first_veto = int(b["episode_tick"][vetoes][0]) if vetoes.any() else None
        comparable = b["episode_tick"][:n] < first_veto if first_veto is not None else np.ones(n, dtype=bool)
        before = {name:bool(np.array_equal(a[name][:n][comparable],b[name][:n][comparable])) for name in ("command","raw_action")}
        first_difference = {}
        for name in ("command", "raw_action", "depth_history_sha256"):
            different = (a[name][:n] != b[name][:n]).reshape(n, -1).any(axis=1)
            first_difference[name] = int(a["episode_tick"][:n][different][0]) if different.any() else None
        fields = ("outcome","reward","first_stair_observed","first_contact_tick","first_collision","first_surfaces","stable_first_support","safe_complete")
        paired.append(dict(slot=old["slot"], course=old["course"], rise_m=old["rise_m"], going_m=old["going_m"],
                           v3={k:old[k] for k in fields}, sweep={k:new[k] for k in fields},
                           identical_initial_depth=old["initial_depth_sha256"]==new["initial_depth_sha256"],
                           first_incremental_veto_tick=first_veto, incremental_veto_count=int(vetoes.sum()),
                           first_exact_difference_in_shared_ticks=first_difference,
                           same_commands_before_first_veto=before["command"],same_joint_actions_before_first_veto=before["raw_action"],
                           identical_full_joint_stream=old["joint_action_stream_sha256"]==new["joint_action_stream_sha256"],
                           same_initial_state_and_scoring=True))

    def tally(group):
        result = {}
        for key in ("v3", "sweep"):
            rows = [r[key] for r in group]
            result[key] = dict(attempts=len(rows), contacted=sum(r["first_stair_observed"] for r in rows),
                               first_collisions=sum(r["first_collision"] for r in rows), stable_first=sum(r["stable_first_support"] for r in rows),
                               safe_complete=sum(r["safe_complete"] for r in rows), outcomes=dict(Counter(r["outcome"] for r in rows)),
                               median_return=float(np.median([r["reward"] for r in rows])))
        result.update(added_veto_lanes=sum(r["first_incremental_veto_tick"] is not None for r in group),
                      identical_first_depth=sum(r["identical_initial_depth"] for r in group),
                      identical_full_joint_stream=sum(r["identical_full_joint_stream"] for r in group))
        return result
    global_veto = min((r["first_incremental_veto_tick"] for r in paired if r["first_incremental_veto_tick"] is not None), default=None)
    before_global = None if global_veto is None else {
        name:sum(r["first_exact_difference_in_shared_ticks"][name] is not None
                 and r["first_exact_difference_in_shared_ticks"][name] < global_veto for r in paired)
        for name in ("command", "raw_action", "depth_history_sha256")
    }
    return dict(sources=sources, overall=tally(paired), by_course={c:tally([r for r in paired if r["course"]==c]) for c in ("up","down","continuous")},
                first_veto_any_lane_tick=global_veto, different_before_first_veto_any_lane=before_global,
                note="Pre-veto equality uses all shared active ticks up to the first candidate-only hold; full-stream equality includes any different episode lengths.",
                lanes=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare-frozen-sweep", type=Path, help="Compare this native candidate directory with the baseline")
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    args = parser.parse_args()
    if args.compare_frozen_sweep:
        comparison = compare_frozen(args.verified_directory, args.compare_frozen_sweep)
        args.output.write_text(json.dumps(comparison, indent=2, allow_nan=False)+"\n")
        print(json.dumps(comparison["overall"]), flush=True)
        raise SystemExit(0)
    cells, source = grade(args.verified_directory)
    proof = json.loads((args.verified_directory / "verified.json").read_text())
    assert proof["arm"] == "random-speed-entry-v3" and proof["optimizer_steps"] == 0
    receipt = Path(proof["receipt"])
    manifest = json.loads(receipt.read_text())
    camera = load_config(args.model)["scene"]["camera"]
    with np.load(receipt.parent / manifest["dataset"]["path"], allow_pickle=False) as raw:
        fields = ("action_slot action_episode_tick action_entry_phase action_requested_command action_command "
                  "action_observed_gravity action_observed_angular depth_slot depth_exposure_tick depth_raw_axial_m "
                  "physics_slot physics_accepted_tick physics_torso_pose physics_foot_pose").split()
        data = {k: raw[k] for k in fields}
    torch.set_num_threads(1)
    relative_ankle_poses(dict(torso_pose=torch.ones(1,7), foot_pose=torch.ones(1,2,7)))
    with multiprocessing.get_context("fork").Pool(5) as pool:
        rows = pool.map(replay, zip(manifest["lanes"], cells, strict=True), chunksize=1)
    out = dict(source_ppo=proof["update"], seed=proof["seed"], receipt=str(receipt), receipt_sha256=file_sha256(receipt),
               dataset_sha256=proof["dataset_sha256"], checkpoint_sha256=proof["checkpoint_sha256"],
               candidate_sha256=file_sha256(Path(__file__).with_name("stair_entry_sweep_evaluation.py")),
               scoring="An incremental warning must replace a positive v3 vx on this unmodified trajectory. Timely true positives are on the actual colliding foot, 20–200 ms before first physical encounter. All added holds before contact in runs that achieved verified first support count as potential false holds. Their physical consequences require closed-loop testing.",
               all=summarize(rows), ascending=summarize([r for r in rows if r["course"]!="down"]),
               downhill=summarize([r for r in rows if r["course"]=="down"]), lanes=rows)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(json.dumps(out["ascending"]), flush=True)
