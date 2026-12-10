# Author: Codex (IIC)
"""Align existing guarded MuJoCo episodes on the first loaded stair face and first tread top."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "2026-12-09-hiking-reproduction"
SIDES = ("left", "right")
PAIR = ("M1-h050-s1000", "M1-h050-s1001")


def load_json(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sole_geometry(physics, course, feet):
    rotations = physics["body_quat_wxyz"][:,1:,None,:]
    base = physics["body_xyz_m"][:,1:,None,:]
    radii = np.array([[sphere["size_m"][0] for sphere in sole] for sole in feet])
    local = np.array([[sphere["pos_local_m"] for sphere in sole] for sole in feet])
    np.testing.assert_allclose(np.linalg.norm(rotations, axis=-1), 1., atol=1e-12)
    twice_cross = 2 * np.cross(rotations[...,1:], local)
    world = base + local + rotations[...,:1] * twice_cross + np.cross(rotations[...,1:], twice_cross)
    span = world[...,0] - course["start_x_m"]
    on_stairs = (span >= 0) & (world[...,0] <= course["landing_end_x_m"]) & (abs(world[...,1]) <= course["width_m"]/2)
    level = np.minimum(1 + np.floor(span / course["going_m"]), course["step_count"])
    surface_z = course["ground_z_m"] + np.where(on_stairs, level * course["riser_height_m"], 0.)
    bottom = world[...,2] - radii
    np.testing.assert_allclose((bottom - surface_z).min(axis=-1), physics["foot_clearance_m"], rtol=0., atol=1e-9)
    # Both verified models have the front sole spheres at local x=+0.12 m.
    assert np.all(local[:,2:,0] > local[:,:2,0])
    return bottom[:,:,2:].min(axis=2), (world[:,:,2:,0] + radii[:,2:]).max(axis=2)


def contact_evidence(p):
    steps, foot, geom = (p[k] for k in ("contact_step", "contact_foot", "contact_terrain_geom"))
    top, force = p["contact_top"], p["contact_wrench_local"][:,0]
    accepted, names = p["accepted"], p["geom_names"]
    tread = np.isin(geom, np.flatnonzero(np.char.startswith(names, "iic_tread_")))
    loaded = accepted[steps] & (foot >= 0) & (geom >= 0) & (p["contact_dist_m"] <= 0) & (force > 0)
    forces, events = {}, {}
    for name, mask in (("riser", tread & ~top), ("tread", tread & top), ("all_top", top)):
        sel = mask & loaded
        normal_load = np.zeros((len(accepted), 2))
        np.add.at(normal_load, (steps[sel], foot[sel]), force[sel])
        forces[name] = normal_load
        if name == "all_top" or not sel.any():
            continue
        first = steps[sel].min()
        first_rows = sel & (steps == first)
        contacts = set(zip(foot[first_rows], geom[first_rows]))
        assert len(contacts) == 1  # A single contacting foot and stair at these first events.
        side, geom_id = contacts.pop()
        events[name] = (first, side, int(names[geom_id].split("_")[-1]))
        if name == "riser":
            frame = p["contact_frame_world"][first_rows,0]
            sign = np.where(p["contact_geom"][first_rows,0] == geom_id, 1, -1)
            np.testing.assert_allclose(frame * sign[:,None], np.tile([-1.,0.,0.], (len(frame),1)), atol=1e-8)
    return events, forces


def examine(folder, terminal, feet):
    meta = load_json(folder / "manifest.json")
    result = load_json(folder / "result.json")
    course = result["course"]
    with np.load(folder / "physics_steps.npz") as source:
        p = {key:source[key] for key in source.files}
    with np.load(folder / "commands.npz") as source:
        cmd = {k:source[k] for k in ("joint_names","inference_id","time_s","position_clip_mask","rate_clip_mask",
                                     "applied_target_rad","lower_rad","upper_rad")}
    assert list(cmd["joint_names"]) == list(p["joint_names"])
    assert str(p["episode_id"]) == folder.name and meta["run_id"] == folder.name
    steps_ok = int(p["accepted"].sum())
    assert np.array_equal(p["accepted"], np.arange(len(p["accepted"])) < steps_ok)
    assert len(p["accepted"]) - steps_ok == int(result["outcome"] == "hardware_limit_exceeded")
    dt = meta["physics_dt_s"]
    np.testing.assert_allclose(np.diff(p["time_pre_s"]), dt, atol=1e-12)
    events, force = contact_evidence(p)
    toe_z, toe_x = sole_geometry(p, course, feet)
    t = p["time_pre_s"]
    joints = list(p["joint_names"])
    knee = [joints.index(side + "_knee_joint") for side in SIDES]
    roll = joints.index("right_ankle_roll_joint")
    waist = joints.index("waist_pitch_joint")
    base = dict(run_id=folder.name, stage=folder.parent.name, seed=meta["seed"], initial_y_m=meta["initial_y_m"],
                height_mm=round(course["riser_height_m"]*1000), outcome=result["outcome"],
                group=("success" if result["outcome"] != "hardware_limit_exceeded" else
                       ("post_tread_failure" if "tread" in events else "pre_tread_failure")))
    poses = p["body_xyz_m"]
    if "tread" in events:
        np.testing.assert_allclose(t[events["tread"][0]], float(terminal["first_loaded_tread_top_s"]))
    else:
        assert not terminal["first_loaded_tread_top_s"]
    np.testing.assert_allclose(t[events["riser"][0]], float(terminal["first_loaded_riser_side_s"]))
    event_rows, window_rows = [], []
    for event, (i, side, level) in events.items():
        assert i > 0
        stamp = t[i]
        edge = course["start_x_m"] + (level-1)*course["going_m"]
        top = course["ground_z_m"] + level*course["riser_height_m"]
        parent = dict(**base, event=event, step=i, sim_s=stamp, foot=SIDES[side], level=level)
        inf = p["inference_id"][i]
        assert cmd["time_s"][inf] <= stamp + 1e-9
        row = dict(**parent, toe_bottom_rel_tread_m=toe_z[i-1,side]-top, toe_front_rel_face_m=toe_x[i-1,side]-edge,
                   ankle_height_rel_tread_m=poses[i-1,side+1,2]-top, sole_clearance_m=p["foot_clearance_m"][i-1,side],
                   torso_x_to_face_m=poses[i-1,0,0]-edge, both_knees_max_abs_speed_rad_s=abs(p["dq_pre_rad_s"][i,knee]).max(),
                   waist_pitch_margin_rad=p["position_margin_rad"][i-1,waist], position_clipped_joints=cmd["position_clip_mask"][inf].sum(),
                   rate_clipped_joints=cmd["rate_clip_mask"][inf].sum())
        row.update(time_to_last_accepted_s=p["time_post_s"][steps_ok-1]-stamp,
                   first_foot_tread_loading_spell_s=None, opposite_tread_delay_s=None)
        if event == "tread":
            same = force["tread"][i:steps_ok, side] > 0
            unloaded = np.flatnonzero(~same)
            spell_length = int(unloaded[0]) if unloaded.size else len(same)
            row["first_foot_tread_loading_spell_s"] = p["time_post_s"][i+spell_length-1] - stamp
            opposite = np.flatnonzero(force["tread"][i:steps_ok, 1-side] > 0)
            if opposite.size:
                row["opposite_tread_delay_s"] = t[i+opposite[0]] - stamp
        event_rows.append(row)
        # Include equal-duration paired windows only, never conditioning the pre and post denominators differently.
        half = round(.2 / dt)
        assert np.isclose(half*dt, .2)
        complete = (i >= half + 1 and i+half <= steps_ok)
        for tag, start, stop in (("before", i-half, i), ("after", i, i+half)):
            detail = dict(**parent, window=tag, full_pair=int(complete))
            keys = ("torso_dx_m", "toe_max_rel_tread_m", "right_ankle_roll_min_margin_rad", "waist_pitch_min_margin_rad",
                    "knee_min_speed_margin_rad_s", "riser_impulse_ns", "tread_impulse_ns",
                    "left_all_top_impulse_ns","right_all_top_impulse_ns","policy_calls","position_clipped_joint_updates",
                    "rate_clipped_joint_updates")
            detail.update(dict.fromkeys(keys))
            if complete:
                # Contact/torque belongs to the step beginning in this window; pose extrema include both boundaries.
                inside = slice(start, stop)
                pose = slice(start-1, stop)
                pick = (cmd["time_s"] >= t[start]-1e-9) & (cmd["time_s"] < t[start]+half*dt-1e-9)
                assert pick.sum() == 10
                dt_rows = (p["time_post_s"]-t)[inside,None]
                detail.update(torso_dx_m=poses[stop-1,0,0]-poses[start-1,0,0],
                              toe_max_rel_tread_m=toe_z[pose,side].max()-top,
                              right_ankle_roll_min_margin_rad=p["position_margin_rad"][pose,roll].min(),
                              waist_pitch_min_margin_rad=p["position_margin_rad"][pose,waist].min(),
                              knee_min_speed_margin_rad_s=p["velocity_margin_rad_s"][pose][:,knee].min(),
                              riser_impulse_ns=(force["riser"][inside]*dt_rows).sum(),
                              tread_impulse_ns=(force["tread"][inside]*dt_rows).sum(),
                              left_all_top_impulse_ns=(force["all_top"][inside]*dt_rows)[:,0].sum(),
                              right_all_top_impulse_ns=(force["all_top"][inside]*dt_rows)[:,1].sum(),
                              policy_calls=int(pick.sum()), position_clipped_joint_updates=cmd["position_clip_mask"][pick].sum(),
                              rate_clipped_joint_updates=cmd["rate_clip_mask"][pick].sum())
            window_rows.append(detail)
    series = []
    if folder.name in PAIR:
        i = events["tread"][0]
        # Comparison stops at the same elapsed time. The failed run's final candidate is separately marked.
        for step in range(i, min(i+round(.984/dt), len(t))):
            inf = p["inference_id"][step]
            series.append(dict(run_id=folder.name, elapsed_start_s=(step-i)*dt, sim_pre_s=t[step],
                               sim_post_s=p["time_post_s"][step], elapsed_end_s=(step+1-i)*dt,
                               accepted=int(p["accepted"][step]), left_top_force_n=force["all_top"][step,0] if p["accepted"][step] else None,
                               right_top_force_n=force["all_top"][step,1] if p["accepted"][step] else None,
                               left_tread_force_n=force["tread"][step,0] if p["accepted"][step] else None,
                               right_tread_force_n=force["tread"][step,1] if p["accepted"][step] else None,
                               right_roll_q_rad=p["q_post_rad"][step,roll], right_roll_dq_rad_s=p["dq_post_rad_s"][step,roll],
                               right_roll_target_rad=cmd["applied_target_rad"][inf,roll],
                               right_roll_pd_nm=p["torque_applied_nm"][step,roll], lower_rad=cmd["lower_rad"][roll]))
    return event_rows, window_rows, series


def pair_differences(events, windows):
    lookup = {x["run_id"]:x for x in events if x["stage"]=="M1" and x["event"]=="riser"}
    before = {x["run_id"]:x for x in windows if x["stage"]=="M1" and x["event"]=="riser" and x["window"]=="before"}
    rows = []
    for seed in range(1000,1010):
        control = lookup[f"M1-h050-s{seed}"]
        for mm in (75,150):
            variant = lookup[f"M1-h{mm:03d}-s{seed}"]
            assert control["initial_y_m"] == variant["initial_y_m"]
            keys = ("sim_s","toe_bottom_rel_tread_m","toe_front_rel_face_m","torso_x_to_face_m",
                    "both_knees_max_abs_speed_rad_s","waist_pitch_margin_rad")
            control_window, variant_window = before[control["run_id"]], before[variant["run_id"]]
            assert control_window["full_pair"] == variant_window["full_pair"] == 1
            window_keys = ("toe_max_rel_tread_m", "torso_dx_m", "waist_pitch_min_margin_rad",
                           "knee_min_speed_margin_rad_s", "position_clipped_joint_updates", "rate_clipped_joint_updates")
            rows.append(dict(reference=control["run_id"], variant=variant["run_id"], seed=seed, variant_height_mm=mm,
                             reference_foot=control["foot"], variant_foot=variant["foot"],
                             **{"delta_"+k:variant[k]-control[k] for k in keys},
                             **{"before_delta_"+k:variant_window[k]-control_window[k] for k in window_keys}))
    return rows


def illustrate(series, out):
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True, constrained_layout=True)
    for rid, color in zip(PAIR, ("#1d6178", "#b54b25")):
        rows = [r for r in series if r["run_id"] == rid]
        t0 = np.array([r["elapsed_start_s"] for r in rows])
        t1 = np.array([r["elapsed_end_s"] for r in rows])
        ok = np.array([r["accepted"] for r in rows], dtype=bool)
        label = "1000 (landing)" if rid == PAIR[0] else "1001 (limit)"
        for ax, k in zip(axes[:2], ("left_top_force_n", "right_top_force_n")):
            ax.plot(t0[ok], [r[k] for r in rows if r["accepted"]], color=color, lw=1.1, label=label)
        q = np.array([r["right_roll_q_rad"] for r in rows])
        axes[2].plot(t1[ok], q[ok], color=color, lw=1.5)
        axes[2].scatter(t1[~ok], q[~ok], marker="x", color=color, s=48)
    axes[0].set_ylabel("Left normal load (N)")
    axes[1].set_ylabel("Right normal load (N)")
    axes[2].set_ylabel("Right ankle roll (rad)")
    axes[2].axhline(series[0]["lower_rad"], color="#444", linestyle="--", lw=1, label="lower bound")
    axes[2].legend(loc="upper left", frameon=False)
    axes[0].legend(loc="upper right", frameon=False)
    axes[2].set_xlabel("Seconds after first loaded tread contact")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hw = load_json(BASE / "hardware-model.json")["foot_geoms"]
    feet = [sorted((g for g in hw if g["link"].startswith(side)), key=lambda g:g["geom_id"]) for side in SIDES]
    terminal = {r["run_id"]:r for r in csv_rows(BASE / "terminal-events.csv")}
    folders = {f.parent.name:f.parent for f in args.matrix.glob("M*/M*/result.json")}
    assert folders.keys() == terminal.keys()
    combined = [[],[],[]]
    for rid in sorted(folders):
        for rows, group in zip(examine(folders[rid], terminal[rid], feet), combined):
            group.extend(rows)
    events, windows, series = combined
    assert Counter(r["group"] for r in events if r["event"] == "riser") == {
        "success":35, "pre_tread_failure":96, "post_tread_failure":36}
    assert len(series)==984
    reasons = Counter()
    for row in events:
        if row["event"] == "riser" and row["group"] != "success":
            reject = load_json(folders[row["run_id"]] / "rejected_step.json")
            code = " + ".join(f"{v['joint']}/{v['field']}" for v in reject["violations"])
            reasons[row["group"], code] += 1
    write_csv(args.output/"failure-phase.csv",
              [dict(group=g, first_violation=code, runs=n) for (g,code),n in sorted(reasons.items())])
    write_csv(args.output/"events.csv", events)
    write_csv(args.output/"windows.csv", windows)
    write_csv(args.output/"height-pairs.csv", pair_differences(events, windows))
    write_csv(args.output/"transfer-pair.csv", series)
    illustrate(series, args.output/"transfer.png")


if __name__ == "__main__":
    main()
