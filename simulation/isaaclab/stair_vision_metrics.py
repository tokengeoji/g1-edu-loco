# Author: Codex (IIC)
"""Paired pre-contact diagnostics from frozen-policy depth intervention traces."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np

MODES = ("normal", "masked", "swapped")
ARMS = (*MODES, "sham")
FEET = ("left", "right")
SETTLE_WINDOW_S = .10
LIFT_M = .02
LIFT_HOLD_S = .02
EDGE_OFFSETS_M = (-.20, -.10, -.05, 0.)
POSE_TOL = 1e-5


def contact_order(event):
    """Earliest physics tick, then impact before top support, then strongest witness."""
    return (event["tick"], event["kind"] not in ("side", "riser", "nonfoot"),
            -event.get("force_n", event.get("normal_n", 0.)), event.get("link", ""),
            event.get("surface", ""), tuple(event.get("point_w", ())), tuple(event.get("normal_w", ())))


def contact_from_manifest(info):
    """Recover same-tick impacts in older probes that saved only the first enumerated point."""
    from simulation.isaaclab.stair_contacts import FOOT_NAMES, MIN_TOP_NORMAL_Z

    events = list(info.get("first_stair_contacts", []))
    events.extend(e for e in (info["first_stair_contact"], info.get("first_riser_collision")) if e)
    guard = info.get("terminal_guard")
    if guard:
        surface = guard["surface"]
        lip = (info["course"] == "down" and surface == "iic_upper_approach"
               and (guard["normal_w"][2] < MIN_TOP_NORMAL_Z or guard["link"] not in FOOT_NAMES)
               and abs(guard["point_w"][0] - info["first_riser_x_m"]) <= .02)
        if surface.startswith(("iic_tread_", "iic_down_tread_")) or lip:
            link = guard["link"]
            foot = FOOT_NAMES.index(link) if link in FOOT_NAMES else None
            events.append(dict(tick=guard["accepted_tick"], kind="side" if foot is not None else "nonfoot",
                               foot=foot, link=link, surface=surface, force_n=guard["normal_n"],
                               point_w=guard["point_w"], normal_w=guard["normal_w"]))
    return min(events, key=contact_order, default=None)


def first_crossing(x, z, target):
    """Interpolate only between adjacent observed samples crossing in forward x."""
    if not len(x) or x[0] >= target:
        return None
    hits = np.flatnonzero((x[:-1] < target) & (x[1:] >= target))
    if not len(hits):
        return None
    i = int(hits[0])
    alpha = (target - x[i]) / (x[i+1] - x[i])
    return float(z[i] + alpha * (z[i+1] - z[i]))


def foot_metrics(ticks, x, z, reset_z, settled_z, start, edge, top, floor, dt, grounded):
    result = dict(reset_z_m=float(reset_z), settled_start_z_m=settled_z,
                  support_loss_onset_s=None, last_support_loss_s=None, final_observed_support_tick=None,
                  descent_onset_s=None, descent_onset_x_minus_riser_m=None, peak_drop_from_settled_start_m=None,
                  lowest_z_minus_tread_m=None, peak_rise_from_settled_start_m=None,
                  peak_z_above_start_surface_m=None, final_precontact_z_above_start_surface_m=None,
                  lift_onset_s=None, lift_onset_tick=None, lift_onset_x_minus_riser_m=None,
                  final_precontact_z_minus_tread_m=None, final_precontact_rise_from_reset_m=None,
                  last_lift_onset_s=None, last_lift_onset_x_minus_riser_m=None, peak_rise_from_reset_m=None,
                  peak_z_minus_tread_m=None, z_minus_tread_at_x_offset_m={}, toe_clearance_at_edge_m=None)
    offsets = result["z_minus_tread_at_x_offset_m"]
    for offset in EDGE_OFFSETS_M:
        height = first_crossing(x, z, edge + offset)
        offsets[f"{offset:.2f}"] = None if height is None else height - top
        if offset == 0 and height is not None:
            # A descending departure edge belongs to its upper platform.
            result["toe_clearance_at_edge_m"] = height - max(floor, top)
    if not len(ticks):
        return result
    if not np.all(np.diff(ticks) == 1):
        raise ValueError("Missing physics ticks inside a pre-contact trajectory")
    result["final_precontact_z_above_start_surface_m"] = float(z[-1] - floor)
    result["peak_z_above_start_surface_m"] = float(z.max() - floor)
    result["final_precontact_z_minus_tread_m"] = float(z[-1] - top)
    result["final_precontact_rise_from_reset_m"] = float(z[-1] - reset_z)
    result["peak_rise_from_reset_m"] = float(z.max() - reset_z)
    result["peak_z_minus_tread_m"] = float(z.max() - top)
    result["lowest_z_minus_tread_m"] = float(z.min() - top)
    # Observations at N+1 sample times demonstrate N elapsed physics intervals.
    hold_intervals = max(1, math.ceil(LIFT_HOLD_S / dt - 1e-10))
    if grounded is not None:
        if grounded.any():
            result["final_observed_support_tick"] = int(ticks[np.flatnonzero(grounded)[-1]])
        losses = np.flatnonzero(grounded[:-1] & ~grounded[1:]) + 1
        for i in losses:
            if i + hold_intervals < len(ticks) and not grounded[i:i+hold_intervals+1].any():
                onset = float((ticks[i] - start) * dt)
                result["last_support_loss_s"] = onset
                if result["support_loss_onset_s"] is None:
                    result["support_loss_onset_s"] = onset
    if settled_z is None:
        return result
    result["peak_rise_from_settled_start_m"] = float(z.max() - settled_z)
    result["peak_drop_from_settled_start_m"] = float(settled_z - z.min())
    below = z <= settled_z - LIFT_M
    for i in np.flatnonzero(below & ~np.r_[False, below[:-1]]):
        if i + hold_intervals < len(ticks) and below[i:i+hold_intervals+1].all():
            result["descent_onset_s"] = float((ticks[i] - start) * dt)
            result["descent_onset_x_minus_riser_m"] = float(x[i] - edge)
            result["below_threshold_at_window_start"] = bool(i == 0)
            break
    elevated = z >= settled_z + LIFT_M
    starts = np.flatnonzero(elevated & ~np.r_[False, elevated[:-1]])
    for i in starts:
        if i + hold_intervals < len(ticks) and elevated[i:i+hold_intervals+1].all():
            onset = float((ticks[i] - start) * dt)
            position = float(x[i] - edge)
            result.update(last_lift_onset_s=onset, last_lift_onset_x_minus_riser_m=position)
            if result["lift_onset_tick"] is None:
                result.update(lift_onset_tick=int(ticks[i]), lift_onset_s=onset, lift_onset_x_minus_riser_m=position,
                              above_threshold_at_window_start=bool(i == 0))
    return result


def rate(n, denominator):
    return dict(n=int(n), denominator=int(denominator), fraction=float(n / denominator) if denominator else None)


def control_contrasts(data, lane, start, stop):
    if "counterfactual_actions" not in data or start is None:
        return {}
    steps = (data["policy_physics_tick"] >= start) & (data["policy_physics_tick"] < stop)
    if "policy_active" in data:
        steps &= data["policy_active"][:, lane]
    actions = data["counterfactual_actions"][steps, lane]
    contrasts = {mode: actions[:, MODES.index(mode)] - actions[:, 0] for mode in ("masked", "swapped")}
    sham_key = "sham_actions" if "sham_actions" in data else "native_actions"
    if sham_key in data:
        comparator = data[sham_key][steps, lane]
        contrasts["native_render_sham"] = comparator - actions[:, 0]
        if sham_key == "sham_actions":
            contrasts["swapped_minus_same_renderer_correct_geometry"] = actions[:, 2] - comparator
    result = {}
    for label, delta in contrasts.items():
        delta = delta[np.isfinite(delta).all(axis=1)].astype(float)
        result[label] = dict(n_same_body_decisions=len(delta), action_rms_difference=None,
                             max_absolute_action_difference=None)
        if len(delta):
            result[label].update(action_rms_difference=float(np.sqrt(np.square(delta).mean())),
                                 max_absolute_action_difference=float(np.abs(delta).max()))
    return result


def prepare(meta, data):
    dt = float(meta["dt_s"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid physics time step")
    ticks = data["physics_tick"]
    decisions = data["policy_physics_tick"]
    lanes = meta["lanes"]
    if ticks.ndim != 1 or len(ticks) == 0 or ticks[0] != 0 or not np.all(np.diff(ticks) == 1):
        raise ValueError("Expected consecutive physics ticks beginning at reset")
    if decisions.ndim != 1 or np.any(np.diff(decisions) <= 0):
        raise ValueError("Unordered policy decision ticks")
    shape = (len(ticks), len(lanes), 2)
    if data["foot_x"].shape != shape or data["foot_z"].shape != shape:
        raise ValueError("Expected two foot landmarks per lane at every physics tick")
    if data["command"].shape != (len(decisions), len(lanes), 3):
        raise ValueError("Expected a 3-vector command per decision and lane")
    if "counterfactual_actions" in data and data["counterfactual_actions"].shape != (len(decisions), len(lanes), 3, 29):
        raise ValueError("Expected normal/masked/swapped 29-axis actions for every same-body query")
    if "active" in data and data["active"].shape != shape[:2]:
        raise ValueError("Invalid lane activity history")

    rows = []
    for lane, info in enumerate(lanes):
        if info["mode"] not in ARMS or info["slot"] != lane:
            raise ValueError("Unknown intervention or lane order")
        contact = contact_from_manifest(info)
        info = {**info, "first_stair_contact": contact}
        end = int(info["end_tick"])
        stop = min(end+1, int(contact["tick"])) if contact is not None else end+1
        valid = (ticks < stop)
        if "active" in data:
            valid &= data["active"][:, lane].astype(bool)
        forward = decisions[(data["command"][:, lane, 0] > 0) & (decisions <= end)]
        start = int(forward[0]) if len(forward) else None
        rows.append(dict(info=info, meta=meta, data=data, lane=lane, ticks=ticks, valid=valid,
                         start=start, stop=stop, dt=dt, decisions=decisions))
    return rows


def measure(row, stop):
    data, lane, info = row["data"], row["lane"], row["info"]
    start = row["start"]
    eligible = row["valid"] & (row["ticks"] < stop)
    eligible &= row["ticks"] >= start if start is not None else False
    t = row["ticks"][eligible]
    result = {}
    for j, foot in enumerate(FEET):
        x = data["foot_x"][eligible, lane, j]
        z = data["foot_z"][eligible, lane, j]
        if not np.isfinite(x).all() or not np.isfinite(z).all():
            raise ValueError("Nonfinite active foot landmark")
        settled_z = None
        if start is not None:
            baseline = (row["valid"] & (row["ticks"] < start)
                        & (row["ticks"] >= start - math.ceil(SETTLE_WINDOW_S / row["dt"])))
            samples = data["foot_z"][baseline, lane, j]
            if len(samples):
                if not np.isfinite(samples).all():
                    raise ValueError("Nonfinite toe height in the settled starting window")
                settled_z = float(np.median(samples))
        ground = None if "foot_grounded" not in data else data["foot_grounded"][eligible,lane,j].astype(bool)
        result[foot] = foot_metrics(t, x, z, data["foot_z"][0, lane, j], settled_z, start,
                                    info["first_riser_x_m"], info["first_tread_z_m"], info["start_surface_z_m"],
                                    row["dt"], ground)
    return result, t


def classify_contact(info):
    contact = info["first_stair_contact"]
    if contact is None:
        return "censored_before_first_stair_contact"
    kind = contact["kind"]
    if kind in ("side", "riser"):
        return "foot_side_or_riser" if contact.get("foot") in (0, 1, "left", "right") else "unclassified"
    if kind in ("top", "nonfoot"):
        return kind
    return "unclassified"


def difference(a, b):
    return None if a is None or b is None else float(b - a)


def pair_controls(normal, other, stop, distance_comparison):
    a, b = normal["info"], other["info"]
    controls = ("seed", "course", "rise_m", "going_m", "first_tread_z_m", "start_surface_z_m", "landmark")
    controls += ("mode",) if distance_comparison else ("distance", "first_riser_x_m")
    if normal["dt"] != other["dt"] or any(a.get(k) != b.get(k) for k in controls):
        return "geometry_seed_or_landmark_mismatch", None
    x = a.get("initial_state_sha256")
    exact = bool(x and x == b.get("initial_state_sha256"))
    err = None
    if "initial_state" in a and "initial_state" in b:
        p, q = np.asarray(a["initial_state"]), np.asarray(b["initial_state"])
        if p.shape != q.shape or p.size == 0 or not (np.isfinite(p).all() and np.isfinite(q).all()):
            return "initial_state_unverified", None
        err = float(np.abs(p-q).max())
        if err > POSE_TOL:
            return "initial_state_mismatch", err
    if not exact and err is None:
        return "initial_state_unverified", None
    if normal["start"] != other["start"]:
        return "forward_command_onset_mismatch", err
    # A decision at t first advances physics at t+1. At an exact terminal
    # decision boundary the parked command cannot affect any joint trajectory.
    i = normal["decisions"] + 1 < stop
    j = other["decisions"] + 1 < stop
    if not np.array_equal(normal["decisions"][i], other["decisions"][j]):
        return "policy_time_mismatch", err
    c = normal["data"]["command"][i,normal["lane"]]
    d = other["data"]["command"][j,other["lane"]]
    if not (np.isfinite(c).all() and np.array_equal(c, d)):
        return "command_mismatch", err
    return None, err


def paired(normal, other, *, distance_comparison=False):
    a, b = normal["info"], other["info"]
    stop = min(normal["stop"], other["stop"])
    reason, err = pair_controls(normal, other, stop, distance_comparison)
    out = dict(pair_id=a["pair_id"], mode=b["mode"], seed=a["seed"], course=a["course"], rise_m=a["rise_m"],
               going_m=a["going_m"], distance=a.get("distance"), excluded=reason,
               initial_state_max_abs_component_difference=err, common_stop_tick_exclusive=stop)
    if distance_comparison:
        out.update(reference_pair_id=a["pair_id"], comparison_pair_id=b["pair_id"])
    if reason:
        return out
    x, tx = measure(normal, stop)
    y, ty = measure(other, stop)
    if not np.array_equal(tx, ty):
        out["excluded"] = "active_physics_ticks_mismatch"
        return out
    out["common_precontact_ticks_after_forward_command"] = len(tx)
    # Spatial alignment is independent of the common clock cutoff. A slower
    # walker may reach the same edge-relative position later, while still airborne.
    spatial_a, _ = measure(normal, normal["stop"])
    spatial_b, _ = measure(other, other["stop"])
    out["other_minus_normal_by_foot"] = {}
    for foot in FEET:
        fa, fb = x[foot], y[foot]
        out["other_minus_normal_by_foot"][foot] = {
            metric: difference(fa[metric], fb[metric]) for metric in
            ("peak_rise_from_reset_m", "peak_rise_from_settled_start_m", "peak_z_minus_tread_m",
             "lift_onset_s", "lift_onset_x_minus_riser_m", "support_loss_onset_s", "last_support_loss_s",
             "descent_onset_s", "descent_onset_x_minus_riser_m", "peak_drop_from_settled_start_m", "lowest_z_minus_tread_m")}
        if fa.get("above_threshold_at_window_start") or fb.get("above_threshold_at_window_start"):
            for metric in ("lift_onset_s", "lift_onset_x_minus_riser_m"):
                out["other_minus_normal_by_foot"][foot][metric] = None
        if fa.get("below_threshold_at_window_start") or fb.get("below_threshold_at_window_start"):
            for metric in ("descent_onset_s", "descent_onset_x_minus_riser_m"):
                out["other_minus_normal_by_foot"][foot][metric] = None
        out["other_minus_normal_by_foot"][foot]["z_minus_tread_at_x_offset_m"] = {
            k: difference(v, spatial_b[foot]["z_minus_tread_at_x_offset_m"][k])
            for k, v in spatial_a[foot]["z_minus_tread_at_x_offset_m"].items()}
    out["first_contact_normal"] = classify_contact(a)
    out["first_contact_other"] = classify_contact(b)
    if distance_comparison:
        out["far_minus_near_by_foot"] = out.pop("other_minus_normal_by_foot")
        out["first_contact_near"] = out.pop("first_contact_normal")
        out["first_contact_far"] = out.pop("first_contact_other")
    return out


def paired_summary(comparisons):
    summaries = []
    strata = defaultdict(list)
    for pair in comparisons:
        strata[(pair["course"], pair["mode"])].append(pair)
    for (course, mode), requested in strata.items():
        admitted = [pair for pair in requested if pair["excluded"] is None]
        classified = {"foot_side_or_riser", "top", "nonfoot"}
        joint = [p for p in admitted if p["first_contact_normal"] in classified
                 and p["first_contact_other"] in classified]
        normal_hits = sum(p["first_contact_normal"] == "foot_side_or_riser" for p in joint)
        other_hits = sum(p["first_contact_other"] == "foot_side_or_riser" for p in joint)
        summaries.append(dict(course=course, mode=mode, paired_conditions=len(requested), matched=len(admitted),
                              jointly_classified_first_contacts=len(joint),
                              normal_first_side_or_riser=rate(normal_hits,len(joint)),
                              other_first_side_or_riser=rate(other_hits,len(joint)),
                              paired_first_side_or_riser_fraction_difference=(
                                  (other_hits-normal_hits)/len(joint) if joint else None)))
    return summaries


def analyze(runs):
    """runs contains (manifest, npz array mapping) pairs from one frozen checkpoint."""
    rows = []
    checkpoints = set()
    for meta, data in runs:
        checkpoints.add(meta["checkpoint_sha256"])
        rows.extend(prepare(meta, data))
    if len(checkpoints) != 1:
        raise ValueError("Expected one frozen checkpoint across runs")
    groups, conditions, by_distance = defaultdict(dict), defaultdict(list), defaultdict(dict)
    lane_results = []
    for r in rows:
        a = r["info"]
        group = groups[(a["course"], a["rise_m"], a["going_m"], a["seed"], a["pair_id"])]
        if a["mode"] in group:
            raise ValueError("Duplicate intervention in a matched group")
        group[a["mode"]] = r
        contact = classify_contact(a)
        key = (a["mode"], a["course"], a["rise_m"], a["going_m"], a.get("distance"))
        conditions[key].append((contact, a.get("first_riser_collision"), "first_riser_collision" in a))
        distance_key = (a["mode"], a["seed"], a["course"], a["rise_m"], a["going_m"])
        by_distance[distance_key].setdefault(a.get("distance"), []).append(r)
        feet, ticks = measure(r, r["stop"])
        lane_results.append(dict(pair_id=a["pair_id"], mode=a["mode"], seed=a["seed"], slot=a["slot"],
            course=a["course"], rise_m=a["rise_m"], going_m=a["going_m"], distance=a.get("distance"),
            landmark=a.get("landmark"), forward_command_tick=r["start"], end_tick=a["end_tick"],
            precontact_stop_tick_exclusive=r["stop"], precontact_ticks_after_forward_command=len(ticks),
            first_contact_class=contact, first_stair_contact=a["first_stair_contact"],
            first_riser_collision=a.get("first_riser_collision"), outcome=a["outcome"],
            first_stair_contact_time_from_command_s=(
                None if a["first_stair_contact"] is None or r["start"] is None else
                float((a["first_stair_contact"]["tick"]-r["start"])*r["dt"])),
            feet=feet, identical_body_counterfactuals=control_contrasts(r["data"],r["lane"],r["start"],r["stop"])))
    comparisons = []
    for group in groups.values():
        for mode in ARMS[1:]:
            if "normal" in group and mode in group:
                comparisons.append(paired(group["normal"], group[mode]))
    same_render = []
    for group in groups.values():
        if "sham" in group and "swapped" in group:
            pair = paired(group["sham"], group["swapped"])
            pair.update(reference_arm="sham", comparison_arm="swapped")
            for old, new in (("other_minus_normal_by_foot", "swapped_minus_sham_by_foot"),
                             ("first_contact_normal", "first_contact_sham"),
                             ("first_contact_other", "first_contact_swapped")):
                if old in pair:
                    pair[new] = pair.pop(old)
            same_render.append(pair)
    distances = []
    for group in by_distance.values():
        if len(group.get("near", [])) == 1 and len(group.get("far", [])) == 1:
            distances.append(paired(group["near"][0], group["far"][0], distance_comparison=True))
    rates = []
    for (mode, course, rise, going, distance), observations in conditions.items():
        contacts = [c for c, _, _ in observations]
        instrumented = [event for _, event, measured in observations if measured]
        first_riser_side = sum(event is not None and event["kind"] in ("side", "riser") and
                               event.get("foot") in (0, 1, "left", "right") for event in instrumented)
        side = contacts.count("foot_side_or_riser")
        censored = contacts.count("censored_before_first_stair_contact")
        unknown = contacts.count("unclassified")
        rates.append(dict(mode=mode, course=course, rise_m=rise, going_m=going, distance=distance,
            trials=len(contacts), censored=censored, unclassified=unknown,
            first_observed_first_riser_collision_was_foot_side_among_all_trials=rate(first_riser_side,len(instrumented)),
            side_or_riser_among_classified_first_contacts=rate(side,len(contacts)-censored-unknown),
            observed_side_or_riser_among_all_trials=rate(side,len(contacts))))
    return dict(checkpoint_sha256=next(iter(checkpoints)),
        methods=dict(foot_order=FEET, action_modes=MODES, allowed_closed_loop_arms=ARMS, lift_threshold_m=LIFT_M, lift_hold_s=LIFT_HOLD_S,
                     position_offsets_from_first_riser_m=EDGE_OFFSETS_M, initial_state_component_tolerance=POSE_TOL,
                     lift_reference="kinematic rise from the median in the last 0.10 s before the first forward command",
                     drop_reference="20 mm below settled toe z for at least 20 ms, with signed tread-plane offsets",
                     support_loss_reference="observed load >1N to unloaded for at least 20ms during the pre-contact window",
                     time_alignment="pre-contact excludes first stair-contact tick and all post-terminal ticks",
                     paired_window="same forward command and common pre-contact physics ticks",
                     position_alignment="first forward crossing independently per lane within its full pre-contact window",
                     collision_unit="first physical stair-interaction tick; an impact takes precedence over simultaneous top support",
                     side_definition="non-top sole contact with a tread collider; its point and normal are retained",
                     geometry="near and far use the same pose/commands and distinct measured first-riser positions",
                     sham="native vs same-geometry render measures the impact of the rendering method",
                     action_rms="per decision and joint, counterfactual depth on exactly the same body history"),
        lanes=lane_results, pairs=comparisons, near_far_pairs=distances, same_render_swap_pairs=same_render,
        paired_contact_rates=paired_summary(comparisons), conditions=rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    sources = []
    for folder in args.runs:
        manifest = json.loads((folder / "manifest.json").read_text())
        with (folder / "results.npz").open("rb") as trace:
            digest = file_digest(trace, "sha256").hexdigest()
            expected = manifest.get("results_sha256")
            if expected is not None and digest != expected:
                raise ValueError(f"Results file digest differs from the manifest in {folder}")
            sources.append(dict(course=sorted({lane["course"] for lane in manifest["lanes"]}),
                                results_sha256=digest, results_hash_present_in_manifest=expected is not None))
            trace.seek(0)
            with np.load(trace, allow_pickle=False) as contents:
                runs.append((manifest, dict(contents)))
    report = analyze(runs)
    report["sources"] = sources
    result = json.dumps(report, allow_nan=False, indent=2)
    args.output.write_text(result + "\n")


if __name__ == "__main__":
    main()
