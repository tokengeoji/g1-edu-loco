# Author: Codex (IIC)
"""Summarize validated episode results and compare all historical M0 columns."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, variance
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "simulation/policy"))
from reproduction_matrix import HISTORICAL, STAGES, build_plan  # noqa: E402


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def historic_metrics(trial, res):
    course, audit = res["course"], res["hardware_limits"]
    sensor = res["policy_depth_sensor"]
    clips = audit["command_clips"]
    feet = res["left_right_landing_contacts_seen"]
    rows = dict(run_id=trial.run_id, opened_utc=res["session_opened_utc"], terrain=res["terrain"],
                step_count=course["step_count"], rise_m=course["riser_height_m"], going_m=course["going_m"],
                approach_m=course["start_x_m"], command_m_s=res["speed_m_s"],
                elapsed_sim_s=res["sim_time_s"], max_forward_m=res["max_progress_x_m"], outcome=res["outcome"],
                left_on_landing=feet[0], right_on_landing=feet[1])
    for n in range(1, 5):
        for side in ("left", "right"):
            rows[f"step{n}_{side}_first_top_s"] = res["first_tread_top_contact_s"].get(str(n), {}).get(side)
    rows.update(hardware_qualified_landing=res["hardware_qualified_landing"],
                rejected_substep_time_s=audit["rejected_substep_time_s"],
                position_excess_rad=audit["position_rad"]["max_excess"], position_joint=audit["position_rad"]["joint"],
                velocity_excess_rad_s=audit["velocity_rad_s"]["max_excess"], velocity_joint=audit["velocity_rad_s"]["joint"],
                torque_excess_nm=audit["actuator_torque_nm"]["max_excess"], torque_joint=audit["actuator_torque_nm"]["joint"],
                position_command_clips=clips["position_joint_updates"], rate_command_clips=clips["target_rate_joint_updates"],
                torque_command_clips=clips["torque_joint_substeps"], camera_frames=sensor["frames_captured"],
                held_inferences=sensor["inferences_reusing_previous_exposure"], depth_capture_hz=sensor["capture_hz"],
                policy_inference_hz=sensor["inference_hz"])
    return rows


def same(old, new):
    if isinstance(new, float) and old:
        return math.isclose(float(old), new, abs_tol=1e-9, rel_tol=0)
    return old == ("" if new is None else str(new))


def wilson95(success, n):
    z = 1.959963984540054
    p = success / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return max(0., center-radius), min(1., center+radius)


def landing_support(path, episode_id):
    """Force-bearing contacts of each foot on the landing's top in the last 0.5 s."""
    with np.load(path / "physics_steps.npz") as physics:
        landing = np.flatnonzero(physics["geom_names"] == "iic_landing").item()
        ts = physics["time_pre_s"]
        ends = physics["time_post_s"]
        window = physics["accepted"] & (ts >= ends[-1] - .5 - 1e-10)
        idx = physics["contact_step"]
        loaded = ((physics["contact_terrain_geom"] == landing) & physics["contact_top"] &
                  (physics["contact_dist_m"] <= 0) & (physics["contact_wrench_local"][:,0] > 0) & window[idx])
        feet = physics["contact_foot"]
        steps = [np.unique(idx[loaded & (feet==foot)]) for foot in (0,1)]
        common = np.intersect1d(*steps)
        return dict(episode_id=episode_id, final_sim_s=ends[-1],
                    recent_left_loaded_duration_s=sum(ends[steps[0]]-ts[steps[0]]),
                    recent_right_loaded_duration_s=sum(ends[steps[1]]-ts[steps[1]]),
                    recent_simultaneous_loaded_s=sum(ends[common]-ts[common]),
                    both_loaded_on_last_accepted_interval=(len(ends)-1 in common))


def summarize(root, out):
    prior = {row["run_id"]:row for row in csv.DictReader(HISTORICAL.read_text().splitlines())}
    plan = build_plan()
    statuses = {}
    for stage in STAGES:
        path = root/stage/"stage-results.json"
        if path.is_file():
            entries = read_json(path)["records"]
        else:
            entries = [read_json(p) for p in sorted((root/stage/"_records").glob("*.json"))]
        for entry in entries:
            if entry["run_id"] in statuses:
                raise ValueError("Duplicate matrix record "+entry["run_id"])
            statuses[entry["run_id"]] = entry
    unexpected = statuses.keys()-{t.run_id for t in plan}
    if unexpected:
        raise ValueError(f"Unregistered IDs: {unexpected}")
    trials = []
    comparisons = []
    support = []
    counts = {}
    for t in plan:
        stage = t.stage
        ref = stage == "M3"
        source = t.reference if ref else t.run_id
        directory = root / ("M0" if ref else stage) / source
        condition = (stage, t.height, t.steps, t.going, t.approach, t.speed, t.knee, t.delay, t.hold)
        row = dict(stage=stage, run_id=t.run_id, episode_id=source, seed=t.seed, initial_y_m=t.y,
                   initial_knee_offset_rad=t.knee, depth_delay_ticks=t.delay, landing_hold_s=t.hold,
                   step_count=t.steps, rise_m=t.height, going_m=t.going, approach_m=t.approach, command_m_s=t.speed,
                   reused=ref, historical_run_id=t.reference if stage == "M0" else "",
                   raw_path=str(directory.relative_to(root)), paper_success="NOT_COMPARABLE")
        entry = statuses.get(t.run_id)
        if entry is None:
            row.update(classification="NOT_RUN", reason="no completed execution/alias record")
        elif entry["status"] != "VALID":
            row.update(classification="INVALID", reason=entry.get("error", "invalid source episode"))
        else:
            try:
                res, meta = (read_json(directory/name) for name in ("result.json", "manifest.json"))
                if meta["run_id"] != source or meta["status"] != "COMPLETE" or res["trace_status"] != "COMPLETE":
                    raise ValueError("Invalid manifest, trace or episode ID")
                if not all((directory/name).is_file() for name in ("depth_frames.npz", "policy_steps.npz",
                              "commands.npz", "physics_steps.npz", "contacts.csv", "trajectory.csv", "terrain.json")):
                    raise ValueError("Missing source artifact")
                metrics = historic_metrics(t, res)
                row.update(metrics)
                row.update(source_commit=meta["source_commit"], width_m=res["course"]["width_m"],
                           manifest_path=str((directory/"manifest.json").relative_to(root)),
                           contacts_path=str((directory/"contacts.csv").relative_to(root)),
                           result_path=str((directory/"result.json").relative_to(root)))
                success = res["hardware_qualified_landing"]
                row.update(classification="SUCCESS" if success else "FAILURE",
                           reason=res["outcome"], policy_steps=meta["inferences"],
                           candidate_steps=meta["candidate_steps"], accepted_steps=meta["accepted_steps"],
                           stop_hold_first_landing_s=res.get("landing_first_reached_s"),
                           continuous_stopped_s=res.get("continuous_stopped_s"))
                for metric in ("position", "rate", "torque"):
                    n = meta["candidate_steps" if metric == "torque" else "inferences"]*29
                    row[metric+"_clip_fraction"] = metrics[metric+"_command_clips"]/n if n else None
                if success and not ref:
                    support.append(landing_support(directory,source))
                if res["outcome"] == "hardware_limit_exceeded":
                    violated = read_json(directory/"rejected_step.json")["violations"]
                    row["failure_type"] = "|".join(v["field"]+"/"+v["joint"] for v in violated)
                    row["violations_json"] = json.dumps(violated, separators=(",", ":"))
                elif not success:
                    row["failure_type"]=res["outcome"]
                if stage == "M0":
                    old = prior[t.reference]
                    if old["run_id"] != t.reference:
                        raise ValueError("Historical source ID mismatch")
                    if set(metrics) != old.keys():
                        raise ValueError("Mismatch between historical columns and metric definitions")
                    keys = [k for k in old if k not in ("run_id", "opened_utc")]
                    diff = {k:{"old":old[k], "new":metrics[k]} for k in keys if not same(old[k],metrics[k])}
                    comparisons.append(dict(reproduction_id=t.run_id, historical_run_id=old["run_id"],
                                            historical_opened_utc=old["opened_utc"], current_opened_utc=metrics["opened_utc"],
                                            **{k:("MATCH" if k not in diff else json.dumps(diff[k])) for k in keys}))
                    row.update(original_opened_utc=old["opened_utc"], historical_evaluated_columns=len(keys),
                               historical_agreement=not diff, historical_differences=json.dumps(diff, separators=(",",":")))
            except (OSError, ValueError, KeyError) as error:
                row.update(classification="INVALID", reason=str(error))
        counts.setdefault(condition, []).append(row)
        trials.append(row)
    conditions = []
    for key, rows in counts.items():
        stage, height, steps, going, approach, speed, knee, delay, hold = key
        valid=[r for r in rows if r["classification"] in ("SUCCESS","FAILURE")]
        n = len(valid)
        success=sum(r["classification"] == "SUCCESS" for r in valid)
        reused=stage == "M3"
        r=dict(stage=stage, rise_m=height, step_count=steps, going_m=going, approach_m=approach,
               command_m_s=speed, initial_knee_offset_rad=knee, depth_delay_ticks=delay, landing_hold_s=hold,
               n_registered=len(rows), n_new_executions=0 if reused else sum(x["classification"]!="NOT_RUN" for x in rows),
               n_referenced=sum(x["classification"]!="NOT_RUN" for x in rows) if reused else 0, valid_n=n, success_n=success, failure_n=n-success,
               invalid_n=sum(x["classification"]=="INVALID" for x in rows),
               not_run_n=sum(x["classification"]=="NOT_RUN" for x in rows), blocked_cases=0,
               success_fraction=success/n if n else None, scope="reused M0; no new trials" if reused else "LAB_SIM")
        for metric,unit in (("elapsed_sim_s","s"),("max_forward_m","m")):
            values=[x[metric] for x in valid]
            r["mean_"+metric]=mean(values) if values else None
            r["sample_variance_"+metric[:-len(unit)-1]+"_"+unit+"2"]=variance(values) if n>=2 else None
        if stage in ("M1","M2","M5") and n:
            r["wilson95_low"], r["wilson95_high"]=wilson95(success,n)
            r["interval_scope"]="conditional on the registered lateral-reset distribution"
        conditions.append(r)
    for factor in ("stair_shoe_friction", "camera_mount_error", "physical_depth_error_distribution"):
        conditions.append(dict(stage="M4",scope=factor, n_registered=0, n_new_executions=0, n_referenced=0,
                               valid_n=0, success_n=0, failure_n=0, invalid_n=0, not_run_n=0, blocked_cases=1,
                               reason="UNKNOWN material/device-specific measurement range"))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"trials.csv", trials)
    write_csv(out/"conditions.csv", conditions)
    write_csv(out/"m0-comparison.csv", comparisons)
    write_csv(out/"landing-support.csv", support)
    return trials, conditions


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new CSV output location")
    args=parser.parse_args()
    summarize(args.root.resolve(), args.output)
