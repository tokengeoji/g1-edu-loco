# Author: Codex (IIC)
"""Render the separate lab VGA stereo camera at recorded, accepted M0 poses. No physics stepping."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "simulation/mujoco/official"))
from g1_sensors import read_camera
from g1stairs.geometry.surfaces import MeasurementOptions, measure_surfaces
from prepare_g1_edu import build_scene
from terrain_scene import course_boxes


def scene(design):
    # Same camera asset, rendering path and model as g1 camera capture.
    tree = build_scene("flat")
    boxes, course = course_boxes("stairs", steps=design["step_count"], step_depth=design["going_m"],
                                 step_height=design["riser_height_m"], approach_m=design["start_x_m"])
    if course != design:
        raise ValueError("course differs from accepted episode")
    for box in boxes:
        geom = ET.SubElement(tree.find("worldbody"), "geom", type="box", name=box["name"])
        for key in ("size", "rgba", "pos"):
            geom.set(key, " ".join(map(str, box[key])))
    return mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))


def restore_pose(model, initial, state, i):
    data = mujoco.MjData(model)
    if i is None:
        data.qpos[:] = initial
        mujoco.mj_forward(model, data)
        return data
    joint = np.array([model.joint(name).id for name in state["joint_names"]])
    data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    data.qpos[model.jnt_qposadr[joint]] = state["q_post_rad"][i]
    mujoco.mj_kinematics(model, data)
    torso = model.body("torso_link").id
    rotation = np.empty(9)
    desired = state["body_quat_wxyz"][i, 0]
    mujoco.mju_quat2Mat(rotation, desired)
    base_rotation = rotation.reshape(3, 3) @ data.xmat[torso].reshape(3, 3).T
    data.qpos[:3] = state["body_xyz_m"][i, 0] - base_rotation @ data.xpos[torso]
    mujoco.mju_mat2Quat(data.qpos[3:7], base_rotation.ravel())
    data.time = state["time_post_s"][i]
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.xpos[torso], state["body_xyz_m"][i, 0], atol=1e-10)
    np.testing.assert_allclose(data.xmat[torso], rotation, atol=1e-10)
    return data


def project(depth, c):
    v, u = np.indices(depth.shape)
    optical = np.stack(((u-c["cx_px"])*depth/c["fx_px"], (v-c["cy_px"])*depth/c["fy_px"], depth), axis=-1)
    return optical @ np.asarray(c["rotation_to_world"]).T + c["translation_world_m"]


def evaluate(points, measurement, design, dest):
    options = MeasurementOptions()
    cell = options.grid_m
    start, half = design["start_x_m"], design["width_m"]/2
    going, rise, n = design["going_m"], design["riser_height_m"], design["step_count"]
    # Assign world samples to a 25 mm XY grid, preserving unseen cells as NaN.
    cols, rows = round(n*going/cell), round(2*half/cell)
    p = points.reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    ix = np.floor((p[:, 0]-start)/cell).astype(int)
    iy = np.floor((p[:, 1]+half)/cell).astype(int)
    keep = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    idx = iy[keep]*cols + ix[keep]
    height = np.full(rows*cols, np.nan)
    order = np.argsort(idx)
    labels, first, counts = np.unique(idx[order], return_index=True, return_counts=True)
    z = p[keep, 2][order]
    for label, begin, count in zip(labels, first, counts):
        height[label] = np.median(z[begin:begin+count])
    height = height.reshape(rows, cols)
    seen = np.isfinite(height)
    truth = np.broadcast_to((1+np.floor((np.arange(cols)+.5)*cell/going))*rise, height.shape)
    np.savez_compressed(dest / "height_map.npz", measured_z_m=height, eval_truth_z_m=truth, observed=seen,
                        cell_size_m=cell, xy_origin_m=[start,-half])
    # Attribute measured surfaces by majority XY support; never use expected z to choose a patch.
    best = {}
    for surface in measurement["treads"]:
        xy = (np.asarray(surface["observed_cells"])+.5)*cell
        level = np.floor((xy[:, 0]-start)/going).astype(int)
        level[(xy[:, 0] >= start+(n-1)*going) & (xy[:, 0] < design["landing_end_x_m"])] = n-1
        valid = (abs(xy[:, 1]) < half) & (level >= 0) & (level < n)
        if not valid.any():
            continue
        hist = np.bincount(level[valid], minlength=n)
        k = int(hist.argmax())
        if hist[k] <= len(level)/2:
            continue
        if k not in best or best[k]["horizontal_sample_count"] < surface["horizontal_sample_count"]:
            best[k] = surface
    matched = []
    for k in range(n):
        surf = best.get(k)
        # Last physical tread and landing have a common top; no isolatable going/back edge there.
        reference = dict(z_m=(k+1)*rise, riser_height_m=rise, tread_depth_m=going if k+1<n else None,
                         width_m=2*half, front_edge_x_m=start+k*going)
        estimates = dict(z_m=None, riser_height_m=None, tread_depth_m=None, width_m=None, front_edge_x_m=None)
        if surf is not None:
            estimates.update({key:surf[key] for key in estimates if key != "front_edge_x_m"})
            estimates["front_edge_x_m"] = surf["edges"]["front"]["position_m"]
        errors = {key:abs(estimates[key]-v) if estimates[key] is not None and v is not None else None
                  for key, v in reference.items()}
        matched.append(dict(step=k+1, observed_surface_id=surf["surface_id"] if surf else None,
                            estimates=estimates, absolute_error_m=errors))
    return dict(valid_pixels=measurement["valid_depth_sample_count"], ground_seen=measurement["ground_observed"],
                flights=len(measurement["stair_flights"]), measured_surfaces=len(measurement["treads"]),
                height_map_cells=seen.size, height_map_observed_cells=int(seen.sum()),
                height_map_observed_mae_m=float(abs(height[seen]-truth[seen]).mean()) if seen.any() else None,
                treads=matched)


def capture(path, output):
    meta = json.loads((path / "manifest.json").read_text())
    terrain = json.loads((path / "terrain.json").read_text())["design"]
    model = scene(terrain)
    results = []
    with np.load(path / "physics_steps.npz") as state:
        accepted = state["accepted"]
        approach = np.flatnonzero(accepted & (state["body_xyz_m"][:, 0, 0] >= terrain["start_x_m"]-.20))
        views = [("initial", None), ("last_accepted", np.flatnonzero(accepted)[-1])]
        if approach.size:
            views.insert(1, ("approach", approach[0]))
        for label, i in views:
            data = restore_pose(model, meta["initial_qpos"], state, i)
            _, depth, optical = read_camera(model, data, stream="depth")
            dest = output / meta["run_id"] / label
            dest.mkdir(parents=True)
            np.save(dest / "depth_m.npy", depth)
            stamp = dict(camera=optical, terrain="stairs", sim_time_s=float(data.time), run_id=meta["run_id"],
                         physics_step=int(i) if i is not None else None, scene="static reconstruction of accepted pose",
                         sample_source="SIM 640x480 front_rgbd; independent of policy")
            (dest / "frame.json").write_text(json.dumps(stamp, indent=2))
            points = project(depth, optical)
            measured = measure_surfaces(points, optical["translation_world_m"], 0., MeasurementOptions())
            scored = evaluate(points, measured, terrain, dest)
            for item in measured["treads"]+measured["observed_ground_patches"]:
                item.pop("observed_cells")
            (dest / "surfaces.json").write_text(json.dumps(measured, indent=2, allow_nan=False))
            results.append(dict(run_id=meta["run_id"], view=label, physics_step=stamp["physics_step"],
                                sim_time_s=float(data.time), design=terrain,
                                depth_sha256=hashlib.sha256((dest / "depth_m.npy").read_bytes()).hexdigest(), **scored))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows = []
    for episode in args.episodes:
        rows.extend(capture(episode, args.output))
    (args.output / "measurements.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
