# Author: Codex (IIC)
"""Replay alternating top supports and lateral motion from frozen, sealed stair evaluations."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_command import FORWARD_INTERVALS, OPERATOR_CLOCK_PROTOCOL, operator_clock_command

HZ = 500
DWELL = 20
DOMINANCE = 2 / 3
MAX_SPEED = .2
MIN_FOOT_ADVANCE_M = .02
EXPECTED_GUARD = "impact-free-balanced-route-slip-v3"
CHECKPOINTS = ("student", "official-zero", "official-one")
BLOCKS = ("nominal0", "nominal1", "heldout10", "heldout20", "distance20")


def shaft_roll(pose):
    """Torso roll about course-forward X, quaternion convention wxyz, degrees."""
    q = pose[:, 3:].astype(np.float64)
    if not np.allclose(np.linalg.norm(q, axis=1), 1., atol=.002, rtol=0):
        raise ValueError("Invalid torso quaternion")
    w, x, y, z = q.T
    return np.rad2deg(np.unwrap(np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))))


def assign_side(load, weighted, threshold):
    speed = np.divide(weighted, load, out=np.zeros_like(load), where=load > 0.)
    supported = (load >= threshold) & (load >= DOMINANCE * load.sum(1)[:, None]) & (speed <= MAX_SPEED)
    if supported.all(axis=1).any():
        raise ValueError("Invalid simultaneous bilateral dominance")
    return np.where(supported[:, 0], 0, np.where(supported[:, 1], 1, -1))


def side_events(side):
    """Confirmation tick is used for pose; 40ms continuous contact is required."""
    if len(side) == 0:
        return []
    cuts = np.flatnonzero(np.diff(side) != 0) + 1
    starts = np.r_[0, cuts]
    stops = np.r_[cuts, len(side)]
    events = []
    for start, stop in zip(starts, stops):
        value = int(side[start])
        if value >= 0 and stop-start >= DWELL and (not events or events[-1][0] != value):
            events.append((value, int(start+DWELL-1)))
    return events


def median(values):
    return None if len(values) == 0 else float(np.median(values))


def slope(values):
    if len(values) < 3:
        return None
    x = np.arange(len(values), dtype=float)
    x -= np.mean(x)
    return float(np.dot(x, values)/np.dot(x, x))


def lane_motion(tick, torso, foot, loads, threshold, center_y, first_stair_tick=None):
    if not np.array_equal(tick, np.arange(1, len(tick)+1)):
        raise ValueError("Expected contiguous accepted physics ticks from one")
    if (torso.shape != (len(tick), 7) or foot.shape != (len(tick), 2, 7)
            or loads.ndim != 4 or loads.shape[:2] != (len(tick), 2) or loads.shape[-1] != 3):
        raise ValueError("Unexpected packed pose or surface load shape")
    if not all(np.isfinite(column).all() for column in (torso, foot, loads)) or threshold <= 0:
        raise ValueError("Invalid pose or load")
    # A lane can have signed normal forces on side faces. Only accepted top forces enter stance.
    load, weighted = (loads[..., i].sum(axis=2, dtype=np.float64) for i in (1, 2))
    if np.min(load, initial=0.) < -1e-5 or np.min(weighted, initial=0.) < -1e-5:
        raise ValueError("Invalid top force or speed")
    tags = assign_side(load, weighted, threshold)
    roll = shaft_roll(torso)
    xc = torso[:, 0].astype(np.float64)
    yc = torso[:, 1].astype(np.float64) - center_y
    standing = (tick > 450) & (tick <= 500)
    roll0, y0 = median(roll[standing]), median(yc[standing])
    cycles, half_steps, windows = [], [], []
    for interval, (start, stop) in enumerate(FORWARD_INTERVALS):
        # tick n describes the result of integrating the command at tick n-1.
        indices = np.flatnonzero((tick > start) & (tick <= stop))
        if not len(indices):
            continue
        events = [(s, indices[i]) for s, i in side_events(tags[indices])]
        half_tuples = list(zip(events, events[1:]))
        interval_halves = []
        for (previous, a), (side, b) in half_tuples:
            segment = slice(a, b+1)
            swing_z = foot[segment, side, 2].astype(np.float64)
            unloaded = bool(has_unloaded_swing(load[segment,side], threshold))
            advance = float(foot[b,side,0]-foot[a,side,0])
            interval_halves.append(dict(forward_interval=interval, side=("L", "R")[side],
                start_tick=int(tick[a]), end_tick=int(tick[b]),
                torso_x_delta_m=float(xc[b]-xc[a]), torso_y_delta_m=float(yc[b]-yc[a]),
                torso_roll_delta_deg=float(roll[b]-roll[a]), foot_x_delta_m=advance,
                unloaded_forward_step=bool(unloaded and advance >= MIN_FOOT_ADVANCE_M),
                foot_y_delta_m=float(foot[b,side,1]-foot[a,side,1]),
                foot_swing_excursion_m=float(swing_z.max()-swing_z.min()),
                swing_unloaded_ticks=int(np.count_nonzero(load[segment,side] < threshold)),
                swing_unloaded_consecutive_40ms=unloaded))
        half_steps.extend(interval_halves)
        group = []
        for j in range(0, len(events)-2, 2):
            (side, a), (_, midpoint), (_, b) = events[j:j+3]
            segment = slice(a,b+1)
            same_side_reversal = np.sign(yc[midpoint]-yc[a])*np.sign(yc[b]-yc[midpoint]) < 0
            one = dict(forward_interval=interval, cycle=len(group)+1, anchor=("L", "R")[side],
                start_tick=int(tick[a]), turn_tick=int(tick[midpoint]), end_tick=int(tick[b]),
                time_s=float((b-a)/HZ), torso_x_delta_m=float(xc[b]-xc[a]),
                torso_y_delta_m=float(yc[b]-yc[a]), torso_y_abs_delta_m=abs(float(yc[b]-yc[a])),
                torso_y_peak_to_peak_m=float(np.ptp(yc[segment])), y_reverses_between_supports=bool(same_side_reversal),
                torso_roll_delta_deg=float(roll[b]-roll[a]), torso_roll_abs_delta_deg=abs(float(roll[b]-roll[a])),
                torso_roll_peak_to_peak_deg=float(np.ptp(roll[segment])),
                end_roll_from_settled_deg=None if roll0 is None else float(roll[b]-roll0),
                end_y_from_settled_m=None if y0 is None else float(yc[b]-y0),
                both_unloaded_and_forward=all(s["unloaded_forward_step"] for s in interval_halves[j:j+2]),
                both_swing_unloaded_40ms=all(s["swing_unloaded_consecutive_40ms"] for s in interval_halves[j:j+2]),
                before_stair_contact=bool(first_stair_tick is None or tick[b] < first_stair_tick))
            group.append(one)
        cycles.extend(group)
        windows.append(dict(forward_interval=interval, exposure_s=len(indices)/HZ,
            stable_support_onsets=len(events), alternating_transfers=len(half_tuples), full_cycles=len(group),
            unmatched_half_cycle=len(half_tuples)%2,
            left_support_onsets=sum(s==0 for s,_ in events), right_support_onsets=sum(s==1 for s,_ in events),
            roll_amplitude_slope_deg_per_cycle=slope([c["torso_roll_peak_to_peak_deg"] for c in group]),
            lateral_amplitude_slope_m_per_cycle=slope([c["torso_y_peak_to_peak_m"] for c in group]),
            roll_abs_from_settled_slope_deg_per_cycle=slope([abs(c["end_roll_from_settled_deg"]) for c in group]) if roll0 is not None else None,
            lateral_abs_from_settled_slope_m_per_cycle=slope([abs(c["end_y_from_settled_m"]) for c in group]) if y0 is not None else None))
    advancing = [c for c in cycles if c["both_unloaded_and_forward"]]
    row = dict(advancing_cycles=len(advancing),
        median_advancing_roll_abs_residual_deg=median([c["torso_roll_abs_delta_deg"] for c in advancing]),
        median_advancing_y_abs_residual_m=median([c["torso_y_abs_delta_m"] for c in advancing]),
        full_cycles=len(cycles), alternating_transfers=len(half_steps),
        bilateral_unloaded_cycles=sum(c["both_swing_unloaded_40ms"] for c in cycles),
        growth_eligible_windows=sum(w["full_cycles"]>=3 for w in windows),
        first_forward_interval_observed=bool(windows), last_tick=int(tick[-1]) if len(tick) else 0,
        settled_roll_deg=roll0, settled_lane_offset_m=y0, terminal_lane_offset_m=float(yc[-1]) if len(tick) else None,
        torso_y_terminal_minus_settled_m=None if y0 is None else float(yc[-1]-y0),
        roll_terminal_minus_settled_deg=None if roll0 is None else float(roll[-1]-roll0),
        median_cycle_y_abs_residual_m=median([c["torso_y_abs_delta_m"] for c in cycles]),
        median_cycle_signed_y_residual_m=median([c["torso_y_delta_m"] for c in cycles]),
        median_cycle_roll_abs_residual_deg=median([c["torso_roll_abs_delta_deg"] for c in cycles]),
        median_cycle_signed_roll_residual_deg=median([c["torso_roll_delta_deg"] for c in cycles]),
        median_cycle_roll_amplitude_deg=median([c["torso_roll_peak_to_peak_deg"] for c in cycles]),
        median_cycle_y_amplitude_m=median([c["torso_y_peak_to_peak_m"] for c in cycles]),
        median_cycle_forward_m=median([c["torso_x_delta_m"] for c in cycles]))
    return row, cycles, half_steps, windows


def has_unloaded_swing(load, threshold):
    unweighted = np.r_[False, load < threshold, False]
    boundaries = np.flatnonzero(unweighted[1:] != unweighted[:-1])
    return np.any(boundaries[1::2]-boundaries[::2] >= DWELL)


def validate_commands(raw, lanes):
    ticks = raw["policy_physics_tick"]
    commands, active = raw["command"], raw["policy_active"]
    if commands.shape != (len(ticks),len(lanes),3) or active.shape != commands.shape[:2]:
        raise ValueError("Invalid commands or masks")
    if not np.array_equal(ticks, np.arange(len(ticks))*10):
        raise ValueError("Unexpected policy clock")
    expected = np.broadcast_to(np.asarray([operator_clock_command(int(t)) for t in ticks])[:,None,:], commands.shape)
    if not np.array_equal(commands[active], expected[active]):
        raise ValueError("Recorded commands differ from external clock")
    return int(active.sum())


def block_analysis(actor, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    data_path = manifest_path.with_name("results.npz")
    with data_path.open("rb") as f:
        digest = file_digest(f,"sha256").hexdigest()
    if manifest["results_sha256"] != digest or manifest["dt_s"] != 1/HZ or manifest["guard_source"] != EXPECTED_GUARD:
        raise ValueError("Data digest, timestep or guard differs")
    if (manifest["foot_surface_load_features"] != ["normal_n","top_normal_n","top_normal_times_slip_n_m_s"]
            or manifest["actor_body_terms"] != ["angular","gravity","command","q_rel","dq","previous_action"]):
        raise ValueError("Unexpected contact or actor observation schema")
    if manifest["command_protocol"] != OPERATOR_CLOCK_PROTOCOL:
        raise ValueError("Expected a fixed external operator clock")
    lanes = manifest["lanes"]
    if sorted(r["slot"] for r in lanes) != list(range(len(lanes))):
        raise ValueError("Invalid lane indices")
    output = {k:[] for k in ("episodes","cycles","half_steps","windows")}
    with np.load(data_path, allow_pickle=False) as data:
        verified = validate_commands(data,lanes)
        slot, tick = data["physics_slot"], data["physics_accepted_tick"]
        torso, foot, loads = data["physics_torso_pose"],data["physics_foot_pose"],data["physics_foot_surface_load"]
        for r in lanes:
            chosen = slot == r["slot"]
            if np.sum(chosen) != r["end_tick"]:
                raise ValueError("Missing positive accepted physics ticks")
            who = {k:r[k] for k in ("slot","case_id","seed","mode","distance","course","rise_m","going_m","initial_state_sha256")}
            who.update(actor=actor,block=manifest["block"],outcome=r["outcome"])
            first = r["first_stair_contact"]
            row, cycles, halves, windows = lane_motion(tick[chosen],torso[chosen],foot[chosen],loads[chosen],
                r["support"]["support_threshold_n"],r["terrain"]["lane_y_m"], None if first is None else first["tick"])
            output["episodes"].append({**who,**row})
            for key, rows in (("cycles",cycles),("half_steps",halves),("windows",windows)):
                output[key].extend({**who,**entry} for entry in rows)
    receipt = dict(actor=actor,block=manifest["block"],checkpoint=manifest["checkpoint_sha256"],results_sha256=digest,
        manifest=str(manifest_path),verified_action_command_rows=verified,episodes=len(lanes))
    return output, receipt


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(episodes):
    measured = ("median_cycle_y_abs_residual_m","median_cycle_signed_y_residual_m","median_cycle_roll_abs_residual_deg",
        "median_cycle_signed_roll_residual_deg","median_cycle_roll_amplitude_deg","median_cycle_y_amplitude_m",
        "median_cycle_forward_m","median_advancing_roll_abs_residual_deg","median_advancing_y_abs_residual_m","torso_y_terminal_minus_settled_m")
    groups = {}
    for e in episodes:
        for course in (e["course"],"all"):
            key = (e["actor"], "nominal" if e["block"].startswith("nominal") else ("distance20" if e["block"] == "distance20" else "heldout"), e["mode"],course)
            groups.setdefault(key, []).append(e)
    result = []
    for (actor,suite,mode,course),rows in sorted(groups.items()):
        counts = np.asarray([r["full_cycles"] for r in rows])
        vals = dict(actor=actor,suite=suite,mode=mode,course=course,episodes=len(rows),
            zero_cycle=int((counts==0).sum()),one_cycle=int((counts==1).sum()),two_cycles=int((counts==2).sum()),
            three_plus_cycles=int((counts>=3).sum()),total_cycles=int(counts.sum()),
            growth_eligible_episodes=sum(r["growth_eligible_windows"]>0 for r in rows),
            advancing_cycles=sum(r["advancing_cycles"] for r in rows),
            episodes_with_advancing_cycles=sum(r["advancing_cycles"]>0 for r in rows),
            cycles_with_both_unloaded=sum(r["bilateral_unloaded_cycles"] for r in rows))
        signed = [r["median_cycle_signed_y_residual_m"] for r in rows if r["median_cycle_signed_y_residual_m"] is not None]
        vals.update(median_residual_left=sum(x>0 for x in signed), median_residual_right=sum(x<0 for x in signed),
                    median_residual_neutral=sum(x==0 for x in signed))
        vals.update({f"episode_median_{k}":median([r[k] for r in rows if r[k] is not None]) for k in measured})
        result.append(vals)
    return result


def pair(episodes):
    actors = {}
    for r in episodes:
        arm = actors.setdefault(r["actor"],{})
        if r["case_id"] in arm:
            raise ValueError("Duplicate case ID")
        arm[r["case_id"]] = r
    out = []
    for i, left in enumerate(CHECKPOINTS):
        for right in CHECKPOINTS[i+1:]:
            a, b = actors.get(left,{}), actors.get(right,{})
            for case in sorted(set(a)&set(b)):
                one, two = a[case],b[case]
                if one["initial_state_sha256"] != two["initial_state_sha256"]:
                    raise ValueError("Paired case has different initial state")
                row = dict(reference=left,comparison=right,case_id=case,block=one["block"],mode=one["mode"],course=one["course"],
                    rise_m=one["rise_m"],going_m=one["going_m"],reference_cycles=one["full_cycles"],
                    comparison_cycles=two["full_cycles"],both_have_cycle=bool(one["full_cycles"] and two["full_cycles"]))
                for k in ("median_cycle_roll_abs_residual_deg","median_cycle_y_abs_residual_m",
                          "median_cycle_roll_amplitude_deg","median_cycle_y_amplitude_m","median_cycle_forward_m"):
                    row["delta_"+k]=None if one[k] is None or two[k] is None else two[k]-one[k]
                out.append(row)
    return out


def paired_summary(paired):
    groups = {}
    for r in paired:
        suite = "nominal" if r["block"].startswith("nominal") else ("distance20" if r["block"]=="distance20" else "heldout")
        for course in (r["course"],"all"):
            groups.setdefault((r["reference"],r["comparison"],suite,r["mode"],course),[]).append(r)
    rows = []
    for (reference,comparison,suite,mode,course), trials in sorted(groups.items()):
        both = [r for r in trials if r["both_have_cycle"]]
        row=dict(reference=reference,comparison=comparison,suite=suite,mode=mode,course=course,
            paired_trials=len(trials),both_cycle=len(both),
            only_reference_cycle=sum(bool(r["reference_cycles"] and not r["comparison_cycles"]) for r in trials),
            only_comparison_cycle=sum(bool(r["comparison_cycles"] and not r["reference_cycles"]) for r in trials),
            neither_cycle=sum(not(r["reference_cycles"] or r["comparison_cycles"]) for r in trials))
        for key in trials[0]:
            if key.startswith("delta_"):
                row["median_"+key]=median([r[key] for r in both])
        rows.append(row)
    return rows


def summarize_growth(windows):
    rows = []
    groups = {}
    for w in windows:
        suite = "nominal" if w["block"].startswith("nominal") else ("distance20" if w["block"] == "distance20" else "heldout")
        for course in (w["course"],"all"):
            groups.setdefault((w["actor"],suite,w["mode"],course),[]).append(w)
    for (actor,suite,mode,course),part in sorted(groups.items()):
        valid = [w for w in part if w["full_cycles"]>=3]
        row = dict(actor=actor,suite=suite,mode=mode,course=course,observed_windows=len(part),
            censored_under_3_cycles=len(part)-len(valid),eligible_windows=len(valid))
        for key in ("roll_amplitude_slope_deg_per_cycle","lateral_amplitude_slope_m_per_cycle",
                    "roll_abs_from_settled_slope_deg_per_cycle","lateral_abs_from_settled_slope_m_per_cycle"):
            values=[w[key] for w in valid if w[key] is not None]
            row["median_"+key]=median(values)
            row["positive_"+key]=sum(v>0 for v in values)
            row["negative_"+key]=sum(v<0 for v in values)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    outputs = {name:[] for name in ("episodes","cycles","half_steps","windows")}
    receipts = []
    for actor in CHECKPOINTS:
        for f in sorted((args.evaluation/actor).glob("*/manifest.json")):
            group, receipt = block_analysis(actor, f)
            receipts.append(receipt)
            for name, rows in group.items():
                outputs[name].extend(rows)
    args.output.mkdir(parents=True,exist_ok=True)
    outputs["paired"] = pair(outputs["episodes"])
    outputs["paired_summary"] = paired_summary(outputs["paired"])
    outputs["summary"] = summarize(outputs["episodes"])
    outputs["growth_summary"] = summarize_growth(outputs["windows"])
    for name, rows in outputs.items():
        write_csv(args.output/(name+".csv"),rows)
    seen = {(r["actor"],r["block"]) for r in receipts}
    expected = {(a,b) for a in CHECKPOINTS for b in BLOCKS}
    if not seen <= expected or len(seen) != len(receipts):
        raise ValueError("Unexpected or duplicated frozen evaluation block")
    audit = dict(complete=seen==expected,expected_blocks=len(expected),missing=sorted(expected-seen),sealed=receipts,courses=["up","down","continuous"],
        command_protocol=OPERATOR_CLOCK_PROTOCOL,physics_hz=HZ,foot_order=["left","right"],
        min_dwell_ticks=DWELL,min_dominance=DOMINANCE,max_accepted_slip_speed_m_s=MAX_SPEED,
        forward_step="receiving ankle unloads for at least 40 ms and advances at least 2 cm over the alternating-transfer interval",
        phase_reference="first confirmed side in each continuous forward-command window; compare same-side support after L-R-L or R-L-R",
        growth="OLS over sequential nonoverlapping same-anchor cycles within a moving command window; minimum 3",
        direction="World Y positive is left of the straight course; point is torso center, not a mass-weighted COM.")
    (args.output/"index.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
