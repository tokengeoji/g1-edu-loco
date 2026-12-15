# Author: Codex (IIC)
"""Grade actual archived pre-contact depth samples against known geometry, offline.

This is a visibility diagnostic. The known scene and accepted camera pose are
used exclusively to label pixels. Nothing here supplies a motion or gate command.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_policy import load_config


def rotation(q):
    w, x, y, z = np.array(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def grade(points, lane):
    x, y, z = points.transpose(2, 0, 1)
    geom = lane["course_geometry"]["geometry"]
    x0 = geom["start_x_m"]
    half_width, going = geom["width_m"]/2, lane["going_m"]
    y = y - lane["lane_world_y_m"]
    z0 = geom["upper_z_m"] if lane["course"] == "down" else 0.
    direction = -1 if lane["course"] == "down" else 1
    first_z = z0 + direction * lane["rise_m"]
    # The departure edge is at the upper of the two approach/tread heights.
    lip_z = max(z0, first_z)
    front = (np.abs(x-x0) <= .04) & (np.abs(z-lip_z) <= .04) & (np.abs(y) <= half_width)
    front_y = y[front]
    front_visible = np.count_nonzero(front.any(axis=0)) >= 4 and np.ptp(front_y) >= .20
    # Label actual returns on the first two tread tops, within 4 cm of a known side.
    first = (x >= x0) & (x < x0+going) & (np.abs(z-first_z) <= .02)
    second = (x >= x0+going) & (x < x0+2*going) & (np.abs(z-first_z-direction*lane["rise_m"]) <= .02)
    top = first | second
    side_y = y[top]
    left = np.count_nonzero((side_y > half_width-.04) & (side_y <= half_width)) >= 2
    right = np.count_nonzero((side_y < .04-half_width) & (side_y >= -half_width)) >= 2
    # Self check against the interior of visible approach/tread tops, far from the discontinuities.
    horizontal = np.zeros_like(x, dtype=bool)
    mid = z[1:-1,1:-1]
    horizontal[1:-1,1:-1] = np.logical_and.reduce([
        np.abs(mid-neighbor) <= .001 for neighbor in
        (z[1:-1,:-2], z[1:-1,2:], z[:-2,1:-1], z[2:,1:-1])])
    region = (np.abs(y) < half_width-.05) & horizontal
    errors = []
    for low, high, height in [(x0-.65, x0, z0), (x0, x0+going, first_z),
                              (x0+going, x0+2*going, first_z+direction*lane["rise_m"])]:
        inner = region & (x > low+.05) & (x < high-.05)
        if inner.any():
            errors.extend(np.abs(z[inner]-height).tolist())
    return dict(valid=int(np.isfinite(x).sum()), front=bool(front_visible), left=bool(left), right=bool(right),
                both=bool(left and right), front_and_both=bool(front_visible and left and right)), errors


def liftoff_events(meta, contacts, raw):
    from landing_audit import check_liftoff
    from simulation.isaaclab.stair_approach_speed_score import FOOT_NAMES, select, stream
    from simulation.isaaclab.stair_first_contact import first_stair_contact_records

    physics = stream(raw, 'physics', 'slot accepted_tick foot_surface_load')
    points = stream(raw, 'contact', 'slot accepted_tick sensor_id surface_id points')
    events = {}
    exclusions = Counter()
    for lane, first in zip(meta['lanes'], contacts, strict=True):
        slot, first_tick = lane['slot'], first['first_stair_contact_tick']
        if first_tick is None:
            exclusions["no_first_stair_contact"] += 1
            continue
        cc = select(points, slot)
        encounters = first_stair_contact_records(lane, meta['surface_names'], meta['terrain_sensor_links'],
                                                  cc['accepted_tick'],cc['sensor_id'],cc['surface_id'],cc['points'])
        feet = {rec['link'] for rec in encounters} & set(FOOT_NAMES)
        collision = first['collision_on_first_stair_contact']
        foot = lane['support']['forbidden_contact']['link'] if collision else next(iter(feet)) if len(feet)==1 else None
        if foot not in FOOT_NAMES:
            exclusions["first_contact_foot_ambiguous_or_nonfoot"] += 1
            continue
        pc = select(physics, slot)
        measured = check_liftoff(pc['accepted_tick'], pc['foot_surface_load'], FOOT_NAMES.index(foot),
                                 lane['support']['support_threshold_n'], first_tick)
        onset = measured['liftoff_tick']
        if onset is None:
            exclusions["no_observed_sustained_unload"] += 1
        else:
            events[slot] = onset
    return events, exclusions


def audit(receipt, model, before_liftoff=False):
    contacts = analyze(receipt)
    meta = json.loads(receipt.read_text())
    cfg = load_config(model)["scene"]["camera"]
    w, h = cfg["pattern_cfg"]["width"], cfg["pattern_cfg"]["height"]
    opt = cfg["pattern_cfg"]
    fx = w*opt["focal_length"]/opt["horizontal_aperture"]
    fy = h*opt["focal_length"]/opt["vertical_aperture"]
    v, u = np.indices((h, w))
    rays = np.stack((np.ones_like(u), -(u+.5-w/2)/fx, -(v+.5-h/2)/fy),axis=-1)
    mount = rotation(cfg["offset"]["rot"])
    offset = np.array(cfg["offset"]["pos"])
    with np.load(receipt.parent/meta["dataset"]["path"]) as raw:
        pslot, ptick, torso = (raw[k] for k in ("physics_slot","physics_accepted_tick","physics_torso_pose"))
        dslot, dtick, frames, raw_depth, processed = (raw[k] for k in (
            "depth_slot","depth_exposure_tick","depth_frame_id","depth_raw_axial_m","depth_processed"))
        aslot, atick, aframe, imhash = (raw[k] for k in (
            "action_slot","action_episode_tick","action_depth_history_frame_ids","action_depth_history_sha256"))
        paction = raw["physics_action_tick"]
        if before_liftoff:
            onsets, exclusions = liftoff_events(meta, contacts, raw)
    groups = defaultdict(list)
    plane_errors = []
    timing = []
    lift_to_contact = []
    decision_to_lift = []
    for lane, contact in zip(meta["lanes"], contacts, strict=True):
        slot, first = lane["slot"], contact["first_stair_contact_tick"]
        if first is None:
            continue
        if before_liftoff and slot not in onsets:
            continue
        anchor = onsets[slot] if before_liftoff else first
        decision, = paction[(pslot == slot) & (ptick == anchor)]
        if decision != atick[(aslot==slot) & (atick<anchor)].max():
            raise ValueError("This is not the last observed actor decision before the event")
        if before_liftoff:
            lift_to_contact.append((first-anchor)*meta["physics_dt_s"])
            decision_to_lift.append((anchor-int(decision))*meta["physics_dt_s"])
        act = (aslot == slot) & (atick == decision)
        history, = aframe[act]
        dlookup = {int(frames[i]):i for i in np.flatnonzero(dslot == slot)}
        indices = [dlookup[int(fid)] for fid in history]
        recorded_hash, = imhash[act]
        if sha256(processed[indices].tobytes()).digest() != recorded_hash.tobytes():
            raise ValueError("Actual actor image history digest mismatch")
        timing.append([(anchor - int(dtick[i]))*meta["physics_dt_s"] for i in indices])
        window = [(index, dtick[index]) for index in indices]
        poses = {int(ptick[j]):torso[j] for j in np.flatnonzero(pslot == slot)}
        poses[0] = lane["initial_state"]["torso_pose"]
        views = defaultdict(list)
        for index, exposure in window:
            if exposure > decision or decision >= anchor:
                raise ValueError("Exposure or decision on wrong side of the event")
            pose = poses[int(exposure)]
            R = rotation(pose[3:])
            camera_xyz = pose[:3] + R @ offset
            world = camera_xyz + (raw_depth[index, :, :, None] * rays) @ (R @ mount).T
            for view, patch in (("raw",world), ("crop",world[18:,16:-16])):
                row, errors = grade(patch, lane)
                views[view].append(row)
                if view == "raw":
                    plane_errors.extend(errors)
        for view, rows in views.items():
            for scope in ("all",lane["course"]):
                groups[(scope, view)].append(rows)
    labels = ("front", "left", "right", "both", "front_and_both")
    result = {}
    for (scope, view), lanes in groups.items():
        final = [windows[-1] for windows in lanes]
        npx = (64*36 if view == "raw" else 32*18)
        result.setdefault(scope,{})[view] = dict(lanes=len(lanes),
            newest_valid_fraction_median=float(np.median([r["valid"]/npx for r in final])),
            newest_frame={label:sum(row[label] for row in final) for label in labels},
            any_one_of_eight_input_frames={label:sum(any(row[label] for row in window) for window in lanes)
                                           for label in labels})
    out = dict(receipt_sha256=sha256(receipt.read_bytes()).hexdigest(),dataset_sha256=meta["dataset"]["sha256"],
        seed=meta["seed"], raw_shape_hw=[h,w], actor_shape_hw=[18,32], actor_history_frames=8,
        classification="Offline geometric visibility of actual valid rays near landmarks, not a perception/estimation success rate.",
        geometry_checks=dict(front="4 distinct image columns, >=20 cm lateral span, within 4 cm in X/Z of known first upper lip",
             sides=">=2 actual tread-top returns per side on first two treads within 4 cm of that known boundary",
             front_and_both="front and both side evidence must occur in a single frame",
             projection="64x36 central subpixels of 192x108 render, release pinhole, accepted torso pose plus mount",
             self_check_interior_horizontal_points=len(plane_errors),
             self_check_interior_horizontal_abs_z_error_mm_p50_p95=(1000*np.percentile(plane_errors,[50,95])).tolist(),
             oldest_frame_age_s_minmax=[min(t[0] for t in timing),max(t[0] for t in timing)],
             newest_frame_age_s_minmax=[min(t[-1] for t in timing),max(t[-1] for t in timing)]),
        last_action_before_first_contact=result,
        legacy_vga_estimator="The VGA normal check takes every fifth pixel and requires 100 surviving normals. "
            "Before validity filtering, at most 66 normals exist on 36x64 and 10 on 18x32; "
            "the unchanged VGA estimator must abstain on both grids.",
        scope="Fixed PPO220 in Isaac. Known geometry and accepted camera extrinsics used only for scoring. "
              "A return near a true boundary does not establish a visible contrast or reliable actor use. "
              "Preprocessing replaces misses with far distance, clips at 2.5 m and blurs the cropped image.")

    if before_liftoff:
        out["last_decision_before_inferred_liftoff"] = out.pop("last_action_before_first_contact")
        out["liftoff_sample"] = dict(
            attempted=len(meta["lanes"]), eligible=len(onsets), excluded=dict(exclusions),
            eligibility_by_course={c:dict(eligible=sum(l["slot"] in onsets for l in meta["lanes"] if l["course"]==c),
                                            attempted=sum(l["course"]==c for l in meta["lanes"]))
                                   for c in ("up","down","continuous")},
            liftoff_to_contact_s_min_median_max=np.percentile(lift_to_contact,[0,50,100]).tolist(),
            decision_before_liftoff_s_min_median_max=np.percentile(decision_to_lift,[0,50,100]).tolist(),
            reason="First contacting foot selected retrospectively from raw accepted contacts; last loaded to "
                   "unloaded transition (10% BW) with >=20ms sustained unloading before that encounter. "
                   "An unloaded foot can still touch the ground. Image evidence is not an online decision to lift.")
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Receipt, or the verified speed-panel run directory")
    cli.add_argument("model", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--before-liftoff",action="store_true")
    cli.add_argument("--speed-panel",action="store_true")
    args = cli.parse_args()
    if args.speed_panel:
        records = {}
        for speed in (.25, .35, .5):
            arm = args.source / f"speed-{int(speed*100):03d}"
            verification = json.loads((arm / "verified.json").read_text())
            source = Path(verification["receipt"])
            if verification["first_burst_speed_m_s"] != speed or verification["ppo_update"] != 220:
                raise ValueError("Unexpected speed panel provenance")
            report = audit(source, args.model, before_liftoff=True)
            if report["receipt_sha256"] != verification["receipt_sha256"]:
                raise ValueError("Speed-panel receipt differs from the verified receipt")
            records[f"{speed:.2f}"] = dict(receipt_sha256=report["receipt_sha256"],
                dataset_sha256=report["dataset_sha256"], sample=report["liftoff_sample"],
                eligible_coverage_by_course=report["last_decision_before_inferred_liftoff"])
        result = dict(definition=report["classification"], scope=report["scope"],
                      criteria={key:report["geometry_checks"][key] for key in ("front","sides","front_and_both")},
                      speeds_m_s=records)
    else:
        result = audit(args.source, args.model, args.before_liftoff)
    args.output.write_text(json.dumps(result, indent=2,allow_nan=False)+"\n")
