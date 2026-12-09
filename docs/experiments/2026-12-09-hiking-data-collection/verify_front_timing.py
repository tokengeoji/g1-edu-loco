# Author: Codex (IIC)
"""Cross-check VGA pose events and CPU replay timestamps against original SIM episodes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


EVENTS = ("initial", "approach", "first_loaded_riser", "first_loaded_tread", "last_accepted")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_frame(folder, row, design):
    stamp = read(folder / "frame.json")
    for key in ("run_id", "frame", "events", "sim_time_s", "pose_after_accepted_step"):
        assert stamp[key] == row[key], (folder, key)
    assert stamp["course"] == design and len(row["treads"]) == design["step_count"]
    optics = stamp["camera"]
    assert optics["size_px"] == [640, 480] and optics["stream"] == "both"
    rot = np.array(optics["rotation_to_world"])
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-10)
    assert np.linalg.det(rot) > 0 and np.isfinite(optics["translation_world_m"]).all()
    with Image.open(folder / "rgb.png") as image:
        assert image.size == (640, 480) and image.mode == "RGB"
        image.load()
    depth = np.load(folder / "depth_m.npy", allow_pickle=False)
    assert depth.shape == (480, 640) and depth.dtype == np.float32
    valid = np.isfinite(depth)
    assert np.count_nonzero(valid) == row["valid_pixels"] and np.all(np.isnan(depth[~valid]))
    low, high = optics["range_m"]
    assert np.all((depth[valid] >= low) & (depth[valid] <= high))
    with np.load(folder / "height_map.npz", allow_pickle=False) as data:
        measured, truth, seen = data["measured_z_m"], data["eval_truth_z_m"], data["observed"]
        assert np.array_equal(np.isfinite(measured), seen) and np.isfinite(truth).all()
        assert seen.size == row["height_map_cells"] and seen.sum() == row["height_map_observed_cells"]
        if seen.any():
            np.testing.assert_allclose(np.abs(measured[seen] - truth[seen]).mean(), row["height_map_observed_mae_m"])
        else:
            assert row["height_map_observed_mae_m"] is None
    surfaces = read(folder / "surfaces.json")
    assert surfaces["valid_depth_sample_count"] == row["valid_pixels"]
    assert len(surfaces["treads"]) == row["measured_surfaces"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    front = args.runs / "front-collection-1209"
    timing = args.runs / "timing-collection-1209"
    all_front = read(front / "measurements.json")
    episodes = {x.parent.name: x.parent for x in (args.runs / "matrix-1209").glob("M*/M*/result.json")}
    assert sorted(episodes) == sorted(r["run_id"] for r in all_front)
    assert sorted(episodes) == sorted(x.stem for x in timing.glob("*.npz"))
    events, rows, timings, treads = Counter(), [], [], []
    face_normals = 0
    old = {(r["run_id"], r["view"]): r for r in read(args.runs / "front-1209" / "measurements.json")}
    comparisons = []
    for report in all_front:
        rid = report["run_id"]
        episode = episodes[rid]
        assert report == read(front / rid / "observations.json")
        design = read(episode / "terrain.json")["design"]
        observed = {name: row for row in report["frames"] for name in row["events"]}
        assert len(observed) == sum(len(row["events"]) for row in report["frames"])
        assert set(report["unavailable_events"]) == set(EVENTS) - observed.keys()
        with np.load(episode / "physics_steps.npz", allow_pickle=False) as dyn:
            post_time, accepted = dyn["time_post_s"], dyn["accepted"]
            steps, geom = dyn["contact_step"], dyn["contact_terrain_geom"]
            stairs = np.flatnonzero(np.char.startswith(dyn["geom_names"], "iic_tread_"))
            loaded = np.isin(geom, stairs) & accepted[steps] & (dyn["contact_dist_m"] <= 0) & (dyn["contact_wrench_local"][:,0] > 0)
            assert observed["initial"]["pose_after_accepted_step"] is None
            assert observed["last_accepted"]["pose_after_accepted_step"] == np.flatnonzero(accepted)[-1]
            approach = np.flatnonzero(accepted & (dyn["body_xyz_m"][:,0,0] >= design["start_x_m"] - 0.20))
            assert bool(approach.size) == ("approach" in observed)
            if approach.size:
                assert observed["approach"]["pose_after_accepted_step"] == approach[0]
            for event, top in (("first_loaded_tread", True), ("first_loaded_riser", False)):
                mask = loaded & (dyn["contact_top"] == top)
                assert bool(mask.any()) == (event in observed)
                if mask.any():
                    first = steps[mask].min()
                    assert observed[event]["sim_time_s"] == dyn["time_pre_s"][first]
                    if not top:
                        hit = mask & (steps == first)
                        signs = np.where(dyn["contact_geom"][hit,0] == geom[hit], 1., -1.)
                        normal = dyn["contact_frame_world"][hit].reshape(-1,3,3)[:,0,:] * signs[:,None]
                        np.testing.assert_allclose(normal, np.tile([-1., 0., 0.], (len(normal), 1)), atol=1e-8)
                        face_normals += len(normal)
        for row in report["frames"]:
            folder = front / rid / row["frame"]
            check_frame(folder, row, design)
            i = row["pose_after_accepted_step"]
            if i is None:
                assert row["sim_time_s"] == 0
            else:
                assert accepted[i] and post_time[i] == row["sim_time_s"]
            for tread in row["treads"]:
                treads.append(dict(run_id=rid, frame=row["frame"], sim_time_s=row["sim_time_s"], step=tread["step"],
                                   reference_going_defined=tread["step"] < design["step_count"],
                                   observed_surface_id=tread["observed_surface_id"], **tread["estimates"],
                                   **{"abs_error_"+k:v for k,v in tread["absolute_error_m"].items()}))
            for event in row["events"]:
                if (rid, event) in old:
                    previous = old[rid, event]
                    digest = hashlib.sha256((folder / "depth_m.npy").read_bytes()).hexdigest()
                    prior_folder = args.runs / "front-1209" / rid / event
                    prior_camera = read(prior_folder / "frame.json")["camera"]
                    camera = read(folder / "frame.json")["camera"]
                    assert all(prior_camera[k] == v for k, v in camera.items() if k != "stream")
                    assert previous["sim_time_s"] == row["sim_time_s"]
                    before = np.load(prior_folder / "depth_m.npy")
                    after = np.load(folder / "depth_m.npy")
                    both = np.isfinite(before) & np.isfinite(after)
                    deltas = np.abs(before[both] - after[both])
                    comparisons.append(dict(run_id=rid, event=event, time_s=row["sim_time_s"],
                                            depth_file_identical=digest == previous["depth_sha256"],
                                            mask_different_pixels=int(np.count_nonzero(np.isfinite(before) != np.isfinite(after))),
                                            jointly_valid_pixels=int(both.sum()), changed_valid_pixels=int((deltas != 0).sum()),
                                            max_difference_m=float(deltas.max())))
        for event in EVENTS:
            row = observed.get(event, {})
            events[event] += bool(row)
            rows.append(dict(run_id=rid, stage=episode.parent.name, event=event,
                             status="OBSERVED" if row else "EVENT_DID_NOT_OCCUR",
                             **{k: row.get(k) for k in ("frame", "pose_after_accepted_step", "sim_time_s",
                                                       "valid_pixels", "flights", "measured_surfaces", "height_map_cells",
                                                       "height_map_observed_cells", "height_map_observed_mae_m")}))
        with np.load(episode / "policy_steps.npz") as policy, np.load(timing / (rid + ".npz")) as stamps:
            assert str(stamps["run_id"]) == rid
            for a, b in (("inference_id", "inference_id"), ("sim_time_s", "time_s")):
                assert np.array_equal(stamps[a], policy[b])
            times = np.column_stack([stamps[k] for k in ("encoder_start_ns", "encoder_end_ns", "actor_start_ns", "actor_end_ns")])
            assert np.all(np.diff(times.reshape(-1)) >= 0)
            timings.append(np.column_stack((np.diff(times, axis=1), times[:,3] - times[:,0])))
    assert len(comparisons) == len(old)
    info = read(timing / "timing.json")
    assert info["original_outputs_equal"]
    all_us = np.vstack(timings) / 1000.
    for i, name in enumerate(("encoder", "assembly", "actor", "total")):
        d = info["timings"][name]
        assert d["n"] == len(all_us) and d["exceeding_20ms"] == np.count_nonzero(all_us[:,i] > 20000)
        np.testing.assert_allclose([d["median_us"], d["p95_us"], d["p99_us"]], np.percentile(all_us[:,i], [50,95,99]))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "front-coverage.csv", rows)
    write_csv(args.output / "front-treads.csv", treads)
    geometry = {k:dict(estimates=sum(t[k] is not None for t in treads),
                       comparable=sum(t["abs_error_"+k] is not None for t in treads))
                for k in ("z_m", "width_m", "riser_height_m", "front_edge_x_m", "tread_depth_m")}
    summary = dict(runs=len(episodes), tread_frame_pairs=len(treads), defined_going=sum(t["reference_going_defined"] for t in treads),
                   geometry=geometry, first_riser_contact_normals_checked=face_normals, frames=sum(len(r["frames"]) for r in all_front),
                   event_counts=events, same_pose_and_time_prior_capture=comparisons,
                   replay={k:v for k,v in info.items() if k not in ("runs","cpu_affinity")})
    (args.output / "front-timing-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
