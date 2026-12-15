# Author: Codex (IIC)
"""Score identical safe-step frozen trials, including unsuccessful and censored approaches."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from simulation.isaaclab.stair_course import strict_course_report_valid
from simulation.isaaclab.stair_command import ARRIVAL_PROTOCOL, OPERATOR_CLOCK_PROTOCOL, operator_clock_command
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_vision_metrics import classify_contact, control_contrasts, measure, prepare


BLOCKS = ("nominal0", "nominal1", "heldout10", "heldout20")
TRACE_KEYS = ("command", "policy_physics_tick", "physics_tick", "active", "foot_x", "foot_z",
              "policy_active", "foot_grounded", "counterfactual_actions", "sham_actions")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def first_contact_geometry(row):
    event = row.get("first_stair_contact")
    if event is None:
        return "censored_before_first_stair_contact"
    if event["kind"] == "nonfoot":
        return "nonfoot_first_stair_contact"
    if row["course"] == "down" and event["surface"] == "iic_upper_approach":
        return "upper_approach_lip"
    if event["surface"] != "iic_tread_1":
        return "later_tread_" + event["kind"]
    direction = "lower" if row["course"] == "down" else "ascending"
    return f"first_{direction}_tread_{event['kind']}"


def score(directory):
    m = json.loads((directory / "manifest.json").read_text())
    raw = directory / "results.npz"
    if sha(raw) != m["results_sha256"] or m["gait_rule_id"] != SAFE_GAIT_RULE_ID:
        raise ValueError(f"Unexpected guard or altered raw data: {directory}")
    with np.load(raw) as archive:
        data = {k: archive[k] for k in TRACE_KEYS if k in archive}
    if m.get("command_protocol") == OPERATOR_CLOCK_PROTOCOL:
        for tick, command, active in zip(data["policy_physics_tick"], data["command"], data["policy_active"], strict=True):
            if np.any(command[active] != operator_clock_command(tick)):
                raise ValueError(f"Recorded command differs from the operator clock at {tick}")
    result = {}
    for r in prepare(m, data):
        row = r["info"]
        key = row["case_id"]
        support = row["support"]
        if (support["slip_checked_ticks"] != support["accepted_steps"] or
                support["contact_balance_route_checked_ticks"] != support["accepted_steps"]):
            raise ValueError(f"Partial physical monitoring for {key}")
        safe = row["outcome"] == "complete"
        if safe and not strict_course_report_valid(support, expected_rule_id=SAFE_GAIT_RULE_ID):
            raise ValueError(f"Unverified completion at {key}")
        contact = row["first_stair_contact"] or {}
        guard = row.get("terminal_guard") or {}
        slip = support.get("slip_violation") or {}
        collision = row["outcome"] in ("foot_side_collision","body_collision")
        if (collision != bool(guard) or guard and (guard["cause"] != row["outcome"]
                or guard["accepted_tick"] != row["end_tick"] or not np.isfinite(guard["normal_n"])
                or guard["normal_n"] <= 0 or not np.isfinite(guard["point_w"]).all())):
            raise ValueError(f"Invalid terminal collision witness: {key}")
        first_tread = collision and guard["surface"] == "iic_tread_1"
        approach_lip = bool(collision and row["course"] == "down" and guard["surface"] == "iic_upper_approach"
                            and abs(guard["point_w"][0]-row["first_riser_x_m"]) <= .02)
        feet, _ = measure(r, r["stop"])
        cf = control_contrasts(data, row["slot"], r["start"], r["stop"]) if r["start"] is not None else {}
        values = dict(case_id=key, slot=row["slot"], block=m["block"],
                      domain=("nominal" if m["block"].startswith("nominal") else
                              "distance" if m["block"] == "distance20" else "heldout"),
                      course=row["course"], rise_cm=round(100*row["rise_m"],2),
                      going_cm=round(100*row["going_m"],2), seed=row["seed"],
                      distance=row["distance"], first_edge_m=row["first_riser_x_m"],
                      initial_root_to_first_edge_m=row["first_riser_x_m"]-row["initial_state"][0],
                      start_shift_x_m=row["reset_delta"]["x_m"], mode=row["mode"],
                      static_friction=row["friction"][0], dynamic_friction=row["friction"][1],
                      exposure_delay=row["delay_exposures"], outcome=row["outcome"], safe_finish=int(safe),
                      collision=int(collision), first_surface_or_lip_collision=int(first_tread or approach_lip),
                      first_tread_collision=int(first_tread), descent_approach_lip_collision=int(approach_lip),
                      first_contact_class=classify_contact(row),
                      first_contact_surface=contact.get("surface"), first_contact_foot=contact.get("link"),
                      first_contact_geometry=first_contact_geometry(row),
                      first_contact_force_n=contact.get("force_n"),
                      first_point_minus_first_edge_x_cm=None if not contact else 100*(contact["point_w"][0]-row["first_riser_x_m"]),
                      first_point_minus_first_tread_top_z_cm=None if not contact else 100*(contact["point_w"][2]-row["first_tread_z_m"]),
                      first_contact_normal_z=None if not contact else contact["normal_w"][2],
                      first_contact_s=None if not contact else contact["tick"]*m["dt_s"],
                      failed_surface=guard.get("surface"), failed_link=guard.get("link"),
                      terminal_contact_force_n=guard.get("normal_n"),
                      terminal_contact_x_m=None if not guard else guard["point_w"][0],
                      terminal_contact_z_m=None if not guard else guard["point_w"][2],
                      terminal_contact_normal_z=None if not guard else guard["normal_w"][2],
                      terminal_limit_joints="|".join(v["joint"] for v in row.get("joint_limit_violations",[]) if "joint" in v),
                      slip=int(bool(slip)), slip_tick=slip.get("accepted_tick"), ascent_levels=support["ascent_levels"],
                      descent_levels=support["descent_levels"], checked_ticks=support["accepted_steps"],
                      bilateral_hold_s=support["bilateral_stop_contact_s"], checkpoint_sha256=m["checkpoint_sha256"],
                      results_sha256=m["results_sha256"])
        values["base_return"] = row.get("base_return")
        credit = row.get("qualified_first_step")
        values.update(first_ordered_support=int((support["descent_levels"] if row["course"]=="down"
                                                else support["ascent_levels"])>0),
                      first_step_bonus=None if credit is None else credit["bonus"],
                      safe_first_step_event=None if credit is None else int(credit["bonus"]>0),
                      first_step_credit_foot=None if credit is None else credit["foot"],
                      first_step_credit_clearance_m=None if credit is None else credit["clearance_m"])
        for name, item in cf.items():
            values[f"same_state_{name}_action_rmse"] = item["action_rms_difference"]
        for foot, item in feet.items():
            values[f"{foot}_lift_onset_s"] = item["lift_onset_s"]
            values[f"{foot}_last_lift_onset_s"] = item.get("last_lift_onset_s")
            values[f"{foot}_peak_precontact_rise_cm"] = (None if item["peak_rise_from_settled_start_m"] is None
                                                        else 100*item["peak_rise_from_settled_start_m"])
            clearance = item["toe_clearance_at_edge_m"]
            values[f"{foot}_edge_clearance_cm"] = None if clearance is None else 100 * clearance
            relative_to_tread = item["z_minus_tread_at_x_offset_m"]["0.00"]
            values[f"{foot}_edge_height_above_first_tread_cm"] = None if relative_to_tread is None else 100 * relative_to_tread
            values[f"{foot}_descent_onset_s"] = item["descent_onset_s"]
        result[key] = (values, np.array(row["initial_state"]), row["initial_state_sha256"])
    return m, result


def summary(rows):
    scored = [r for r in rows if r["safe_first_step_event"] is not None]
    returns = [r["base_return"] for r in rows if r["base_return"] is not None]
    return dict(n=len(rows), base_return_n=len(returns), mean_base_return=None if not returns else sum(returns)/len(returns),
                first_step_evaluable=len(scored),
                safe_first_step_events=sum(r["safe_first_step_event"] for r in scored),
                first_ordered_support=sum(r["first_ordered_support"] for r in rows),
                safe_finish=sum(r["safe_finish"] for r in rows),
                collision=sum(r["collision"] for r in rows), loaded_slip=sum(r["slip"] for r in rows),
                first_surface_or_lip_collision=sum(r["first_surface_or_lip_collision"] for r in rows),
                first_tread_collision=sum(r["first_tread_collision"] for r in rows),
                descent_approach_lip_collision=sum(r["descent_approach_lip_collision"] for r in rows),
                completed_ascent_levels=sum(r["ascent_levels"] for r in rows),
                completed_descent_levels=sum(r["descent_levels"] for r in rows),
                outcomes=dict(Counter(r["outcome"] for r in rows)),
                first_contacts=dict(Counter(r["first_contact_class"] for r in rows)),
                first_contact_geometry=dict(Counter(r["first_contact_geometry"] for r in rows)))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare(root, branches, target, require_all, *, distance=False):
    all_rows, manifests, states = [], [], defaultdict(dict)
    for branch in branches:
        for block in (*BLOCKS, "distance20") if distance else BLOCKS:
            folder = root / branch / block
            if not (folder / "manifest.json").is_file() and not require_all:
                continue
            meta, evidence = score(folder)
            n = 75 if block.startswith("nominal") else 48
            if len(evidence) != n:
                raise ValueError(f"Missing trials in {folder}")
            manifests.append(dict(branch=branch, block=block, n=n, sha256=sha(folder / "manifest.json"),
                                   command_protocol=meta.get("command_protocol", ARRIVAL_PROTOCOL),
                                   checkpoint_sha256=meta["checkpoint_sha256"], raw_sha256=meta["results_sha256"]))
            for key,(row,state,_) in evidence.items():
                states[branch][key]=state
                all_rows.append(dict(branch=branch,**row))
    if not all_rows:
        raise ValueError("No completed blocks available")
    if len({m["command_protocol"] for m in manifests}) != 1:
        raise ValueError("Cannot compare actors evaluated with different command protocols")
    groups = defaultdict(list)
    conditions = defaultdict(list)
    overall = defaultdict(list)
    for row in all_rows:
        fields = (row["branch"],row["domain"],row["course"],row["mode"])
        groups[fields].append(row)
        conditions[(*fields,row["rise_cm"],row["going_cm"])].append(row)
        overall[row["branch"],row["domain"],row["mode"]].append(row)
    def rates(mapping):
        for k, values in sorted(mapping.items()):
            labels = ("branch","domain","course","mode","rise_cm","going_cm")
            yield dict(zip(labels,k),**summary(values))
    rates_by_course=list(rates(groups))
    rates_by_condition=list(rates(conditions))
    domain_rates=[dict(branch=k[0],domain=k[1],mode=k[2],**summary(v)) for k,v in sorted(overall.items())]
    bands = defaultdict(list)
    for row in all_rows:
        band = "5_to_10_cm" if row["rise_cm"]<=10. else "15_to_20_cm"
        for course in ("all",row["course"]):
            bands[row["branch"],row["domain"],row["mode"],course,band].append(row)
    band_rates = [dict(branch=key[0],domain=key[1],mode=key[2],course=key[3],rise_band=key[4],**summary(rows))
                  for key,rows in sorted(bands.items())]
    pair_groups, paired_rows, paired_scores = [], [], []
    row_index = {(r["branch"],r["case_id"]):r for r in all_rows}
    if len(branches)>1:
        left=states[branches[0]]
        for branch in branches[1:]:
            right=states[branch]
            if require_all and left.keys()!=right.keys():
                raise ValueError("Different A/B trial cells")
            keys=sorted(left.keys()&right.keys())
            if not keys:
                continue
            max_delta=max(float(np.max(np.abs(left[k]-right[k]))) for k in keys)
            if any(not np.isfinite(left[k]).all() or not np.isfinite(right[k]).all() for k in keys) or max_delta>1e-5:
                raise ValueError("Initial condition mismatch")
            pair_groups.append(dict(reference=branches[0],other=branch,shared_trials=len(keys),
                                    max_initial_state_abs_delta=max_delta))
            accumulated = defaultdict(list)
            for key in keys:
                a,b=row_index[branches[0],key],row_index[branch,key]
                fixed=("course","rise_cm","going_cm","seed","first_edge_m","start_shift_x_m",
                       "mode","static_friction","dynamic_friction","exposure_delay")
                if any(a[x]!=b[x] for x in fixed):
                    raise ValueError(f"Unmatched physical or visual condition for {key}")
                pair=dict(reference=branches[0],other=branch,case_id=key,domain=a["domain"],
                          course=a["course"],mode=a["mode"],rise_cm=a["rise_cm"],going_cm=a["going_cm"],
                          reference_outcome=a["outcome"],other_outcome=b["outcome"])
                for endpoint in ("safe_finish","first_surface_or_lip_collision","collision","slip","safe_first_step_event","first_ordered_support","base_return"):
                    pair[f"delta_{endpoint}"]=None if a[endpoint] is None or b[endpoint] is None else b[endpoint]-a[endpoint]
                paired_rows.append(pair)
                accumulated[a["domain"],a["mode"],a["course"]].append(pair)
                accumulated[a["domain"],a["mode"],"all"].append(pair)
            for (domain,mode,course),subset in sorted(accumulated.items()):
                group=dict(reference=branches[0],other=branch,domain=domain,mode=mode,course=course,n=len(subset))
                for endpoint in ("safe_finish","first_surface_or_lip_collision","collision","slip","safe_first_step_event","first_ordered_support","base_return"):
                    vals=[r[f"delta_{endpoint}"] for r in subset if r[f"delta_{endpoint}"] is not None]
                    group.update({f"{endpoint}_paired_n":len(vals),f"{endpoint}_increased":sum(v>0 for v in vals),
                                  f"{endpoint}_decreased":sum(v<0 for v in vals),
                                  f"{endpoint}_mean_delta":sum(vals)/len(vals) if vals else None})
                paired_scores.append(group)
    target.mkdir(parents=True,exist_ok=True)
    write_csv(target/"lanes.csv",all_rows)
    def flatten(rows):
        for record in rows:
            yield {k:(json.dumps(v,sort_keys=True) if isinstance(v,dict) else v) for k,v in record.items()}
    write_csv(target/"course-rates.csv",list(flatten(rates_by_course)))
    write_csv(target/"condition-rates.csv",list(flatten(rates_by_condition)))
    write_csv(target/"domain-rates.csv",list(flatten(domain_rates)))
    write_csv(target/"rise-band-rates.csv",list(flatten(band_rates)))
    if paired_rows:
        write_csv(target/"paired-lanes.csv",paired_rows)
        write_csv(target/"paired-summary.csv",paired_scores)
    payload=dict(guard=SAFE_GAIT_RULE_ID,artifacts=manifests,paired_reset_checks=pair_groups,paired_summary=paired_scores,
                 course_rates=rates_by_course,condition_rates=rates_by_condition,rise_band_rates=band_rates,
                 domain_rates=domain_rates)
    (target/"scores.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path); p.add_argument("branches",nargs="+")
    p.add_argument("--output",type=Path,required=True); p.add_argument("--partial",action="store_true")
    p.add_argument("--distance",action="store_true",help="Require the extra matched near/far 20 cm panel")
    a=p.parse_args()
    m=compare(a.root,a.branches,a.output,not a.partial,distance=a.distance)
    print([(r["branch"],r["block"],r["n"]) for r in m["artifacts"]],flush=True)


if __name__=="__main__":
    main()
