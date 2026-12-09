# Author: Codex (IIC)
"""Measure the independent SIM VGA stereo camera at observable events in each recorded rollout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

PREVIOUS = Path(__file__).resolve().parents[1] / "2026-12-09-hiking-reproduction"
sys.path.insert(0, str(PREVIOUS))
import measure_front as bench
from g1_sensors import HEIGHT, WIDTH, write_rgb_png
import mujoco


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def checkpoints(physics, course):
    accepted = physics["accepted"]
    available = np.flatnonzero(accepted)
    picked = {"initial": -1, "approach": None, "first_loaded_riser": None,
              "first_loaded_tread": None, "last_accepted": int(available[-1]) if available.size else -1}
    approach = np.flatnonzero(accepted & (physics["body_xyz_m"][:, 0, 0] >= course["start_x_m"] - .20))
    if approach.size:
        picked["approach"] = int(approach[0])
    geom = physics["contact_terrain_geom"]
    steps = physics["contact_step"]
    tread_ids = [i for i, name in enumerate(physics["geom_names"]) if name.startswith("iic_tread_")]
    loaded = (np.isin(geom, tread_ids) & accepted[steps] &
              (physics["contact_dist_m"] <= 0.) & (physics["contact_wrench_local"][:, 0] > 0.))
    for key, top in (("first_loaded_riser", False), ("first_loaded_tread", True)):
        hits = np.flatnonzero(loaded & (physics["contact_top"] == top))
        if hits.size:
            # The contact solver saw the pose at the START of this integration.
            picked[key] = int(steps[hits[0]]) - 1
    return picked


def capture(args):
    episode, output = args
    run_id = episode.name
    target = output / run_id
    target.mkdir()
    meta = json.loads((episode / "manifest.json").read_text())
    course = json.loads((episode / "terrain.json").read_text())["design"]
    assert meta["run_id"] == run_id and meta["status"] == "COMPLETE"
    with np.load(episode / "physics_steps.npz", allow_pickle=False) as physics:
        events = checkpoints(physics, course)
        state = {key: physics[key] for key in ("joint_names", "q_post_rad", "body_xyz_m", "body_quat_wxyz", "time_post_s")}
    model = bench.scene(course)
    rows = []
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for step in sorted({i for i in events.values() if i is not None}):
            labels = [name for name, i in events.items() if i == step]
            data = bench.restore_pose(model, meta["initial_qpos"], state, step if step >= 0 else None)
            frame = "initial" if step < 0 else f"post-{step}"
            folder = target / frame
            folder.mkdir()
            rgb, depth, optical = bench.read_camera(model, data, renderer, stream="both")
            write_rgb_png(folder / "rgb.png", rgb)
            np.save(folder / "depth_m.npy", depth, allow_pickle=False)
            stamp = dict(run_id=run_id, frame=frame, events=labels, pose_after_accepted_step=step if step>=0 else None,
                         sim_time_s=float(data.time), camera=optical, sensor="independent SIM front_rgbd", course=course)
            write_json(folder / "frame.json", stamp)
            points = bench.project(depth, optical)
            measurement = bench.measure_surfaces(points, optical["translation_world_m"], 0., bench.MeasurementOptions())
            scores = bench.evaluate(points, measurement, course, folder)
            for patch in measurement["treads"] + measurement["observed_ground_patches"]:
                patch.pop("observed_cells")
            write_json(folder / "surfaces.json", measurement)
            rows.append(dict(run_id=run_id, stage=episode.parent.name, frame=frame, events=labels,
                             pose_after_accepted_step=stamp["pose_after_accepted_step"], sim_time_s=stamp["sim_time_s"], **scores))
    unavailable = [name for name, step in events.items() if step is None]
    report = dict(run_id=run_id, unavailable_events=unavailable, frames=rows)
    write_json(target / "observations.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    episodes = sorted(x.parent for x in args.matrix.glob("M*/M*/result.json"))
    if not episodes:
        parser.error("No matrix episodes")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(capture, ((episode, args.output) for episode in episodes)))
    write_json(args.output / "measurements.json", reports)


if __name__ == "__main__":
    main()
