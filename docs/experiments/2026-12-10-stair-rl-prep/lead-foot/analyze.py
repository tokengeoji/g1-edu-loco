# Author: Codex (IIC)
"""Measure first lift, first forward swing and first tread support from accepted SIM steps."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


SIDES = ("left", "right")
MODEL_FILE = Path(__file__).resolve().parents[2] / "2026-12-09-hiking-reproduction/hardware-model.json"
COHORTS = {"ascent-matrix": ("matrix-1209", 167),
           "ascent-heights": ("height-prep-1210/height", 40),
           "descent": ("stair-descent-1210/descent", 90)}


def spans(mask):
    """Half-open runs of True samples, including runs touching either endpoint."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def record(row, name, choices, times, swing=False):
    """Report ties at the solver sampling interval and leave unobserved times blank."""
    valid = [(start, side, dx) for start, side, dx in choices]
    first = min((start for start, _, _ in valid), default=None)
    at_first = [(side, dx) for start, side, dx in valid if start == first]
    row[name + "_foot"] = "none" if not at_first else (
        SIDES[at_first[0][0]] if len(at_first) == 1 else "tie")
    row[name + "_s"] = None if first is None else round(times[first], 6)
    if swing:
        dx = at_first[0][1] if len(at_first) == 1 else None
        row[name + "_dx_m"] = None if dx is None else round(dx, 6)


def analyze(folder, cohort, model):
    manifest = json.loads((folder / "manifest.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    course = result["course"]
    row = dict(cohort=cohort, run_id=folder.name, seed=manifest["seed"],
               height_mm=round(1000 * abs(course["riser_height_m"])),
               command_vx_m_s=manifest["forward_m_s"], outcome=result["outcome"])
    with np.load(folder / "commands.npz") as commands:
        moving = np.flatnonzero(commands["velocity_command"][:, 0] > 0)
        first_inference = commands["inference_id"][moving[0]]
        row["command_s"] = round(commands["time_s"][moving[0]], 6)

    # Forces and contact masks refer to solver interval starts. Poses refer to their ends.
    with np.load(folder / "physics_steps.npz") as p:
        accepted = p["accepted"]
        n = int(accepted.sum())
        assert manifest["status"] == "COMPLETE" and n == manifest["accepted_steps"]
        np.testing.assert_array_equal(accepted, np.arange(len(accepted)) < n)
        assert str(p["episode_id"]) == folder.name == manifest["run_id"]
        assert list(p["body_names"])[1:] == ["left_ankle_roll_link", "right_ankle_roll_link"]
        assert manifest["physics_dt_s"] == .002
        t = p["time_pre_s"][:n]
        t_post = p["time_post_s"][:n]
        onset = np.flatnonzero(p["inference_id"][:n] == first_inference)[0]
        assert abs(t[onset] - row["command_s"]) < 1e-8
        contact = p["foot_contact"][:n]
        positions = p["body_xyz_m"][:n, 1:]
        x = positions[:, :, 0]
        # World x of the foremost point of the four spherical contact geoms on each foot.
        soles = [[g for g in model["foot_geoms"] if g["link"].startswith(side)] for side in SIDES]
        local = np.array([[g["pos_local_m"] for g in sole] for sole in soles])
        radii = np.array([[g["size_m"][0] for g in sole] for sole in soles])
        q = p["body_quat_wxyz"][:n, 1:, None]
        twice_cross = 2 * np.cross(q[..., 1:], local)
        offset = local + q[..., :1] * twice_cross + np.cross(q[..., 1:], twice_cross)
        toe_x = (x[..., None] + offset[..., 0] + radii).max(axis=-1)
        step, foot = p["contact_step"], p["contact_foot"]
        terrain = p["contact_terrain_geom"]
        tread = list(p["geom_names"]).index("iic_tread_1")
        force = p["contact_wrench_local"][:, 0]
        valid = ((step < n) & (foot >= 0) & (terrain >= 0) & p["contact_top"]
                 & (p["contact_dist_m"] <= 0) & (force > 0))
        all_load = np.zeros((n, 2))
        tread_load = np.zeros((n, 2))
        np.add.at(all_load, (step[valid], foot[valid]), force[valid])
        on_tread = valid & (terrain == tread)
        np.add.at(tread_load, (step[on_tread], foot[on_tread]), force[on_tread])
        np.testing.assert_array_equal(all_load > 0, p["foot_loaded_top"][:n])

    threshold = .1 * model["model_total_mass_kg"] * np.linalg.norm(manifest["gravity_m_s2"])
    row["both_loaded_at_command"] = int(all(all_load[onset] >= threshold))
    double = np.all(all_load >= threshold, axis=1)
    # Require a documented two-foot stance before lift. Discard reset settling and
    # any swing already in progress at command onset.
    ready = np.logical_or.accumulate(double)
    swings = []
    for side in range(2):
        for start, end in spans(~contact[:, side]):
            if start < onset or start == 0 or not ready[start - 1]:
                continue
            bearing = all_load[start:end, 1-side] >= threshold
            lost = np.flatnonzero(~bearing)
            supported_ticks = lost[0] if len(lost) else len(bearing)
            # x[start-1] and x[end-1] correspond to liftoff and next touchdown pre-state.
            dx = x[end-1, side] - x[start-1, side] if end < n else None
            swings.append((start, side, supported_ticks, dx))

    # Continuous unloaded time and spatial displacement thresholds are analysis choices.
    # Forward swing additionally requires an observed subsequent touchdown.
    for ms in (20, 40, 80):
        choices = [(start, side, dx) for start, side, length, dx in swings if length >= ms // 2]
        record(row, f"lift_{ms}ms", choices, t, swing=True)
    for mm in (30, 50, 100):
        choices = [(start, side, dx) for start, side, length, dx in swings
                   if length >= 10 and dx is not None and dx >= mm / 1000]
        record(row, f"forward_{mm}mm", choices, t, swing=True)

    crossings = [(indices[0], side, None) for side in range(2)
                 if (indices := np.flatnonzero(toe_x[:, side] >= course["start_x_m"])).size]
    record(row, "edge_cross", crossings, t_post)
    for name, mask, duration in (("tread_touch", tread_load > 0, 1),
                                 ("tread_support", tread_load >= threshold, 20)):
        choices = [(start, side, None) for side in range(2) for start, end in spans(mask[:, side])
                   if end - start >= duration]
        record(row, name, choices, t)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory containing the three raw trace cohorts")
    parser.add_argument("output", type=Path, help="New CSV")
    args = parser.parse_args()
    model = json.loads(MODEL_FILE.read_text())
    rows = []
    for cohort, (relative, count) in COHORTS.items():
        files = sorted((args.runs / relative).rglob("physics_steps.npz"))
        if len(files) != count:
            raise ValueError(f"{cohort}: expected {count} episode traces, found {len(files)}")
        rows.extend(analyze(file.parent, cohort, model) for file in files)
    assert len({row["run_id"] for row in rows}) == len(rows)
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
