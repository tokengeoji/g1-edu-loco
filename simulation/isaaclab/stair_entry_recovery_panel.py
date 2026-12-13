"""Run or independently score matched frozen v3/v4 operator-command experiments."""
import argparse
from collections import Counter
from hashlib import file_digest
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_command import OPERATOR_ONLY_EVAL
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_random_command import ORDINAL_ENTRY, WAYPOINT_MODES, RandomSpeedSchedule


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(output, parent, expected, mode, seed):
    from simulation.isaaclab.stair_width_evaluation import isolated_rollout

    output.mkdir(parents=True, exist_ok=True)
    spec = dict(mode=mode, seed=seed, rollout=0)
    _, metadata = isolated_rollout(output, Path("/workspace/stair-model"), "entry-recovery-"+mode,
                                   seed, "student_mean", 75, parent, expected, command_experiment=spec)
    return output/"partial-traces"/metadata["episode_archive"]["receipt_path"]


def score(receipt):
    manifest = json.loads(receipt.read_text())
    lanes = manifest["lanes"]
    assert len(lanes) == 75 and manifest["status"] == "recorded" and manifest["policy_mode"] == "student_mean"
    spec = lanes[0]["course_geometry"]["command_experiment"]
    mode = spec["mode"]
    dataset = receipt.parent / manifest["dataset"]["path"]
    contact = analyze(receipt)  # Checks raw data digest, accepted clock and contact witnesses.
    schedule = RandomSpeedSchedule(75, spec["seed"], spec["rollout"], waypoints=mode in (*WAYPOINT_MODES,OPERATOR_ONLY_EVAL))
    with np.load(dataset, allow_pickle=False) as archive:
        names = ["action_slot", "action_episode_tick", "action_accepted_tick", "action_entry_reason",
                 "action_command", "action_requested_command", "action_terminal_cause", "physics_slot", "physics_torso_pose",
                 "action_entry_phase", "action_entry_swing_foot", "physics_foot_surface_load"]
        if mode == OPERATOR_ONLY_EVAL:
            names += ["action_operator_reason", "action_entry_foot_odometry_m", "action_entry_waypoint_origin_m"]
        if mode in WAYPOINT_MODES:
            names += ["action_entry_foot_odometry_m", "action_entry_waypoint_origin_m",
                      "action_entry_waypoint_index", "action_entry_retreats"]
        data = {k: archive[k] for k in names}
    ticks = data["action_episode_tick"]
    nominal = {int(t): schedule.requested(t) for t in np.unique(ticks)}
    rows = []
    for lane, hit in zip(lanes, contact, strict=True):
        slot = lane["slot"]
        cfg, support = lane["course_geometry"], lane["support"]
        assert cfg["command_experiment"] == spec and (lane["outcome"] == "complete") == lane["success"]
        assert lane["accepted_ticks"] == support["accepted_steps"] and cfg["finish_hold_s"] == 1.
        mask = data["action_slot"] == slot
        clock, reasons, cmd = ticks[mask], data["action_entry_reason"][mask].astype(str), data["action_command"][mask]
        np.testing.assert_array_equal(data["action_requested_command"][mask], [nominal[t][slot] for t in clock])
        np.testing.assert_array_equal(clock, np.arange(len(clock))*10)
        assert data["action_terminal_cause"][mask][-1] == lane["outcome"]
        if lane["success"]:
            assert lane["course"] == "down" or support["ascent_levels"] == 4
            assert lane["course"] == "up" or support["descent_levels"] == 4
            assert lane["course"] != "continuous" or support["upper_crossed_s"] is not None
            assert support["stopped_s"] >= 1. and support["forbidden_contact"] is None and not support["slip_violation"]
        counts = Counter(reasons)
        runs = {}
        for reason, block in groupby(reasons):
            runs[reason] = max(runs.get(reason,0), len(list(block)))
        report = dict(slot=slot, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                      outcome=lane["outcome"], reached=int(hit["first_stair_contact_observed"]),
                      first_collision=int(hit["collision_on_first_stair_contact"]),
                      first_stable=int(not hit["first_stair_contact_later_treads_only"]
                                       and (support["descent_levels"] if lane["course"] == "down"
                                            else support["ascent_levels"]) >= 1),
                      ordered_up=support["ascent_levels"], ordered_down=support["descent_levels"],
                      safe=int(lane["success"]), time_s=lane["accepted_s"], landing_observed_s=support["landing_first_reached_s"],
                      hold_s=support["stopped_s"], counts=dict(counts), longest_policy_steps=runs,
                      final_root_xyz=lane["last_accepted_state"]["torso_pose"][:3],
                      final_feet_xyz=[p[:3] for p in lane["last_accepted_state"]["foot_pose"]],
                      lane_center_y_m=lane["lane_world_y_m"], finish_x_m=cfg["geometry"]["finish_x_m"],
                      right_boundary_x_m=cfg["geometry"]["landing_end_x_m"])
        transfers = np.flatnonzero(data["action_entry_phase"][mask] == b"traverse")
        if transfers.size:
            from simulation.isaaclab.stair_entry_transfer_replay import force_witness
            j = int(transfers[0])
            foot = int(data["action_entry_swing_foot"][mask][j])
            loads = data["physics_foot_surface_load"][data["physics_slot"] == slot]
            report["transfer"] = force_witness(int(clock[j]), foot, loads[:,:,manifest["surface_names"].index("iic_tread_1")],
                                               support["support_threshold_n"])
        if mode in (*WAYPOINT_MODES,OPERATOR_ONLY_EVAL):
            operator_reasons = data["action_operator_reason"][mask].astype(str) if mode == OPERATOR_ONLY_EVAL else reasons
            braking = operator_reasons == "operator_waypoint_braking"
            stopped = operator_reasons == "operator_waypoint_hold"
            np.testing.assert_array_equal(cmd[stopped], np.zeros((int(stopped.sum()),3), dtype=cmd.dtype))
            measured = data["action_entry_foot_odometry_m"][mask]
            xyz = np.vstack([lane["initial_state"]["torso_pose"],data["physics_torso_pose"][data["physics_slot"]==slot]])
            if stopped.any():
                j = np.flatnonzero(stopped)[0]
                report["first_waypoint_hold"] = dict(tick=int(clock[j]), torso_xyz=xyz[clock[j],:3].tolist(),
                                                    body_displacement_x_m=float(xyz[clock[j],0]-xyz[0,0]),
                                                    odometry_m=float(measured[j]),
                                                    first_lip_odometry_m=float(data["action_entry_waypoint_origin_m"][mask][j]))
            report["braking_steps"] = int(braking.sum())
            if mode in WAYPOINT_MODES:
                report["retreats"] = int(data["action_entry_retreats"][mask][-1])
        rows.append(report)
    def totals(group):
        return dict(trials=len(group),reached=sum(x["reached"] for x in group),first_collision=sum(x["first_collision"] for x in group),
                    first_stable=sum(x["first_stable"] for x in group),safe=sum(x["safe"] for x in group),
                    reasons=dict(Counter(x["outcome"] for x in group)),
                    lanes_braked=sum(bool(x.get("braking_steps")) for x in group),
                    lanes_waypoint_hold=sum("first_waypoint_hold" in x for x in group),
                    lanes_retreated=sum(bool(x.get("retreats")) for x in group),
                    gates_transferred=sum("transfer" in x for x in group),
                    gates_transferred_verified=sum(bool(x.get("transfer",{}).get("qualified")) for x in group))
    return dict(mode=mode,checkpoint_sha256=manifest["checkpoint_sha256"],seed=manifest["seed"],spec=spec,
                receipt=str(receipt),receipt_sha256=digest(receipt),dataset_sha256=manifest["dataset"]["sha256"],
                overall=totals(rows),by_course={k:totals([x for x in rows if x["course"]==k])
                                                for k in ["up","down","continuous"]},lanes=rows)


def compare(first, second):
    panels = []
    for receipt in (first, second):
        record = json.loads(receipt.read_text())
        data = receipt.parent / record["dataset"]["path"]
        if digest(data) != record["dataset"]["sha256"]:
            raise ValueError("Unverified dataset in fixed-panel comparison")
        with np.load(data, allow_pickle=False) as archive:
            initial = archive["action_episode_tick"] == 0
            slots = archive["action_slot"][initial]
            np.testing.assert_array_equal(slots, np.arange(75))
            inputs = tuple(archive[key][initial] for key in
                           ("action_body_history","action_depth_history_sha256","action_raw_action","action_requested_command"))
        panels.append((record, inputs))
    (a, inputs_a), (b, inputs_b) = panels
    if (a["checkpoint_sha256"],a["seed"],a["policy_mode"]) != (b["checkpoint_sha256"],b["seed"],b["policy_mode"]):
        raise ValueError("Control and treatment must share a frozen policy and seed")
    same_streams = [int(np.all(x.reshape(75,-1)==y.reshape(75,-1),axis=1).sum())
                    for x,y in zip(inputs_a,inputs_b,strict=True)]
    lanes = zip(a["lanes"],b["lanes"],strict=True)
    same_initial = same_geometry = 0
    changed = []
    for left,right in lanes:
        same_initial += left["initial_state"] == right["initial_state"]
        same_geometry += left["course_geometry"]["geometry"] == right["course_geometry"]["geometry"]
        if left["outcome"] != right["outcome"]:
            changed.append(dict(slot=left["slot"],before=left["outcome"],after=right["outcome"]))
    return dict(trials=75,checkpoint_sha256=a["checkpoint_sha256"],seed=a["seed"],
                receipts=[str(first),str(second)],receipt_sha256=[digest(first),digest(second)],
                identical_initial_states=same_initial,identical_geometries=same_geometry,
                identical_initial_body_depth_action_request=dict(zip(("body","depth","action","request"),same_streams)),
                terminal_outcome_changes=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--mode", choices=(ORDINAL_ENTRY,*WAYPOINT_MODES,OPERATOR_ONLY_EVAL))
    parser.add_argument("--seed", type=int, default=31001)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.compare:
        args.output.write_text(json.dumps(compare(*args.compare), indent=2)+"\n")
        raise SystemExit(0)
    if args.score:
        receipt = args.score
    elif args.checkpoint and args.sha256 and args.mode:
        receipt = run(args.output.parent, args.checkpoint, args.sha256, args.mode, args.seed)
    else:
        parser.error("Use --score RECEIPT or --checkpoint PATH --sha256 DIGEST --mode MODE")
    args.output.write_text(json.dumps(score(receipt), indent=2, allow_nan=False)+"\n")
