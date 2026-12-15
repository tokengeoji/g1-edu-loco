# Author: Codex (IIC)
"""Audit the recorded stereo exposures and eight actual encoder slots at descent events."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "2026-12-09-hiking-reproduction" / "hardware-model.json"
CROP = np.s_[:, 18:, 16:48]


def optical_rays(camera):
    width, height = camera["policy_grid_px"]
    hf, vf = np.tan(np.deg2rad(camera["policy_grid_fov_deg"]) / 2)
    row, col = np.mgrid[:height, :width]
    return np.stack((np.ones_like(row), (1 - 2*(col+.5)/width)*hf,
                     (1 - 2*(row+.5)/height)*vf), axis=-1)


def top_face(raw, labels, origin, directions, geom):
    """Intersect the known box top in axial metres; IDs only label valid recorded returns."""
    centre, radius = (np.asarray(geom[k]) for k in ("pos", "size"))
    dz = directions[..., 2]
    axial = np.divide(centre[2]+radius[2]-origin[:, None, None, 2], dz,
                      out=np.full_like(dz, np.nan), where=dz < 0)
    xy = origin[:, None, None, :2] + axial[..., None]*directions[..., :2]
    mask = ((labels == geom["id"]) & (axial > 0)
            & np.all(np.abs(xy-centre[:2]) <= radius[:2]+1e-8, axis=-1))
    np.testing.assert_allclose(raw[mask], axial[mask], rtol=0, atol=.000505)
    return mask


def adjacency_count(a, b):
    vertical = (a[:, 1:] & b[:, :-1]) | (b[:, 1:] & a[:, :-1])
    horizontal = (a[:, :, 1:] & b[:, :, :-1]) | (b[:, :, 1:] & a[:, :, :-1])
    return vertical.sum((1, 2)) + horizontal.sum((1, 2))


def exposure_measures(data, meta, boxes):
    raw, ids = data["raw_axial_m"], data["visible_geom_id"]
    valid = np.isfinite(raw)
    np.testing.assert_array_equal(valid, ~data["invalid_mask"])
    np.testing.assert_array_equal(valid, ids >= 0)
    rays = optical_rays(meta["camera"])
    directions = np.einsum("hwi,fji->fhwj", rays, data["rotation_to_world"])
    origin = data["origin_xyz_m"]
    upper, first = (top_face(raw, ids, origin, directions, boxes[name])
                    for name in ("iic_upper_approach", "iic_tread_1"))
    cap = meta["camera"]["encoder_saturation_m"]
    a, b = upper[CROP] & (raw[CROP] < cap), first[CROP] & (raw[CROP] < cap)
    counts = dict(raw_valid_px=valid.sum((1, 2)), raw_first_top_px=first.sum((1, 2)),
                  crop_valid_px=valid[CROP].sum((1, 2)), crop_first_top_px=first[CROP].sum((1, 2)),
                  crop_below_cap_first_top_px=b.sum((1, 2)), crop_below_cap_upper_top_px=a.sum((1, 2)),
                  crop_lip_adjacent_pairs=adjacency_count(a, b))
    return counts, (a, b)


def physical_events(physics, design, geom, spheres):
    accepted = physics["accepted"]
    poses, quat = physics["body_xyz_m"], physics["body_quat_wxyz"][:, 1:, None, :]
    step = physics["contact_step"]
    surface, foot = physics["contact_terrain_geom"], physics["contact_foot"]
    loaded = (accepted[step] & physics["contact_top"] & (foot >= 0)
              & (physics["contact_dist_m"] <= 0) & (physics["contact_wrench_local"][:, 0] > 0))
    first_contacts = np.flatnonzero(loaded & (surface == geom["iic_tread_1"]["id"]))
    ids = physics["inference_id"]
    times, post = physics["time_pre_s"], physics["time_post_s"]
    events = [("reset", 0., 0)]
    edge = design["start_x_m"]
    geometry = [[s for s in spheres if s["link"] == name] for name in physics["body_names"][1:]]
    local = np.array([[s["pos_local_m"] for s in foot_shapes] for foot_shapes in geometry])
    radii = np.array([[s["size_m"][0] for s in foot_shapes] for foot_shapes in geometry])
    double_cross = 2*np.cross(quat[..., 1:], local)
    offset = local + quat[..., :1]*double_cross + np.cross(quat[..., 1:], double_cross)
    front = (poses[:, 1:, None, 0] + offset[..., 0] + radii).max(axis=(1, 2))
    for name, reached in (("torso_20cm_before_lip", poses[:, 0, 0] >= edge-.20),
                          ("first_sole_crosses_lip", front >= edge)):
        indices = np.flatnonzero(accepted & reached)
        if indices.size:
            i = indices[0]
            events.append((name, post[i], ids[i]))
    if first_contacts.size:
        contact = first_contacts[np.argmin(step[first_contacts])]
        i, side = step[contact], foot[contact]
        past = step[loaded & (surface == geom["iic_upper_approach"]["id"]) & (foot == side) & (step < i)]
        if past.size:
            j = past.max()
            events.append(("last_upper_load_of_first_landing_foot", post[j], ids[j]))
        events.append(("first_lower_tread_load", times[i], ids[i]))
    events.append(("terminal_action", post[-1], ids[-1]))
    return events


def read_trial(folder, spheres, example=None):
    meta, terrain = (json.loads((folder / f).read_text()) for f in ("manifest.json", "terrain.json"))
    if not (meta["status"] == "COMPLETE" and meta["run_id"] == terrain["run_id"] == folder.name):
        raise ValueError(f"Incomplete or mismatched episode: {folder}")
    boxes = {box["name"]: box for box in terrain["world_geoms"]}
    with np.load(folder/"depth_frames.npz") as d, np.load(folder/"policy_steps.npz") as p:
        tf, tp, history = d["exposure_s"], p["time_s"], p["frame_id"]
        np.testing.assert_array_equal(d["frame_id"], np.arange(len(tf)))
        np.testing.assert_array_equal(p["exposure_s"], tf[history])
        np.testing.assert_array_equal(p["encoder_input"], d["processed"][history])
        counts, masks = exposure_measures(d, meta, boxes)
        base = dict(run_id=folder.name, height_mm=round(1000*terrain["design"]["riser_height_m"]),
                    seed=meta["seed"])
        frames = [dict(**base, frame_id=i, exposure_s=round(float(t), 6),
                       **{k: int(v[i]) for k, v in counts.items()}) for i, t in enumerate(tf)]
        with np.load(folder/"physics_steps.npz") as phys:
            events = physical_events(phys, terrain["design"], boxes, spheres)
        snapshots = []
        for event, when, tick in events:
            slots = history[tick]
            latest = slots[-1]
            # Historical slots can repeat the same exposure, especially just after reset.
            seen = counts["crop_below_cap_first_top_px"][slots] > 0
            adjacent = counts["crop_lip_adjacent_pairs"][slots] > 0
            snapshots.append(dict(**base, event=event, event_s=round(float(when), 6),
                                  inference_id=int(tick), inference_s=round(float(tp[tick]), 6),
                                  frame_ids=" ".join(map(str, slots)), latest_exposure_s=round(float(tf[latest]), 6),
                                  latest_first_top_px=int(counts["crop_below_cap_first_top_px"][latest]),
                                  latest_lip_pairs=int(counts["crop_lip_adjacent_pairs"][latest]),
                                  slots_with_first_top=int(seen.sum()), distinct_frames_with_first_top=len(set(slots[seen])),
                                  slots_with_lip_pair=int(adjacent.sum()), latest_invalid_crop_px=576-int(counts["crop_valid_px"][latest])))
            if example and event == "first_sole_crosses_lip":
                plot_example(example, folder.name, tp[tick], tf[latest], d, latest, masks)
        return frames, snapshots


def plot_example(path, name, t, exposure, d, idx, masks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.15), layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    ims = (axes[0].imshow(d["raw_axial_m"][idx], vmin=.3, vmax=3, cmap=cmap, interpolation="nearest"),
           axes[1].imshow(d["processed"][idx], vmin=0, vmax=1, cmap="viridis", interpolation="nearest"))
    for axis, im, label in zip(axes[:2], ims, ("Axial depth (m)", "Encoder input (0–1)")):
        fig.colorbar(im, ax=axis, orientation="horizontal", shrink=.8, label=label)
    upper, lower = masks
    axes[2].imshow(upper[idx].astype(int) + 2*lower[idx], vmin=0, vmax=2,
                   cmap=ListedColormap(["#cccccc", "#2460a3", "#e79224"]), interpolation="nearest")
    for axis, title in zip(axes, ("Raw stereo depth", "Processed depth", "Below-cap crop labels")):
        axis.set_title(title, fontsize=10)
        axis.set_axis_off()
    axes[2].text(.5, -.14, "Blue: upper approach\nOrange: first lower tread", ha="center",
                 va="top", transform=axes[2].transAxes, fontsize=9)
    fig.suptitle(f"{name} · first sole crossing · policy {t:.3f} s / exposure {exposure:.3f} s", fontsize=11)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def write_rows(file, rows):
    writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--example", default="down-h150-s1000")
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.stage.glob("*/result.json"))
    if not folders:
        parser.error("No episode folders")
    args.output.mkdir(exist_ok=True, parents=True)
    spheres = json.loads(MODEL.read_text())["foot_geoms"]
    frames, events = [], []
    for folder in folders:
        episode_frames, snapshots = read_trial(folder, spheres, args.output/"edge-depth.png" if folder.name == args.example else None)
        frames.extend(episode_frames)
        events.extend(snapshots)
    # Write deterministic compressed data without embedding a host filename or timestamp.
    with (args.output/"frames.csv.gz").open("xb") as out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
                write_rows(stream, frames)
    with (args.output/"events.csv").open("x", newline="") as f:
        write_rows(f, events)
    print(f"{len(folders)} episodes, {len(frames)} exposures, {len(events)} policy/event links")


if __name__ == "__main__":
    main()
