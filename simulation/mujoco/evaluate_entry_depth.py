# Author: Codex (IIC)
"""Render metric stereo approach frames, then score an isolated depth-only estimator."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'simulation/mujoco/official'))
from g1_sensors import HEIGHT, WIDTH, read_camera
import prepare_g1_edu
from terrain_scene import course_boxes


def scene(terrain, rise, going):
    tree = prepare_g1_edu.build_scene('flat')
    boxes, design = course_boxes(terrain, steps=4, step_depth=going, step_height=rise)
    world = tree.find('worldbody')
    world.find("geom[@name='floor']").set('pos', f"0 0 {design['ground_z_m']}")
    for box in boxes:
        geom = ET.SubElement(world, 'geom', name=box['name'], type='box')
        for key in ('pos', 'size', 'rgba'):
            geom.set(key, ' '.join(map(str, box[key])))
    return mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode')), design


def render(args):
    prepare_g1_edu.ASSETS = args.assets
    prepare_g1_edu.URDF = args.urdf
    seed, goings, rises, distances = ((80261, [.275], [.05, .15], [.75, 1.15])
                                     if args.split == 'development' else
                                     (92051, [.265, .285], [.05, .065, .1, .15, .2], [.48, .72, 1.03, 1.35]))
    rng = np.random.default_rng(seed)
    rows = []
    for terrain in ('stairs', 'stairs_down', 'stairs_up_down', 'flat'):
        for i, rise in enumerate(rises if terrain != 'flat' else [0.]):
            going = goings[i % len(goings)]
            model, design = scene(terrain, rise, going)
            data = mujoco.MjData(model)
            with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
                for j, distance in enumerate(distances):
                    yaw, pitch, roll = np.deg2rad(rng.uniform([-15, -4, -4], [15, 4, 4]))
                    lateral = rng.uniform(-.22, .22)
                    data.qpos[:3] = [design.get('start_x_m', .85) - distance, lateral,
                                     .79 + design.get('upper_z_m', 0.) * (terrain == 'stairs_down')]
                    # Active yaw-pitch-roll in body coordinates, in radians.
                    quat = np.empty(4)
                    identity = np.eye(3)
                    data.qpos[3:7] = [1., 0., 0., 0.]
                    for axis, angle in ((2, yaw), (1, pitch), (0, roll)):
                        mujoco.mju_axisAngle2Quat(quat, identity[axis], angle)
                        mujoco.mju_mulQuat(data.qpos[3:7], data.qpos[3:7].copy(), quat)
                    mujoco.mj_forward(model, data)
                    _, depth, optics = read_camera(model, data, renderer, stream='depth')
                    key = f'{terrain}-{i:02}-{j:02}'
                    encoded = np.rint(np.nan_to_num(depth, nan=0.) * 1000.).astype('uint16')
                    np.savez_compressed(args.output / f'{key}.npz', depth_mm=encoded)
                    camera = np.array(optics['translation_world_m'])
                    forward = np.array(optics['rotation_to_world'])[:2, 2]
                    optical_yaw = np.degrees(np.arctan2(forward[1], forward[0]))
                    rows.append(dict(frame=key, split=args.split, seed=seed, terrain=terrain,
                                     rise_m=rise, going_m=going, root_distance_m=distance,
                                     root_y_m=lateral, yaw_pitch_roll_deg=np.degrees([yaw,pitch,roll]).tolist(),
                                     expected_normal_heading_deg=-float(optical_yaw),
                                     expected_distance_m=design.get('start_x_m', .85)-camera[0],
                                     expected_center_m=-camera[1], camera=optics,
                                     file_sha256=hashlib.sha256((args.output / f'{key}.npz').read_bytes()).hexdigest()))
    (args.output / 'frames.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


def evaluate(args):
    from g1stairs.geometry.entry_edge import estimate_entry
    rows = []
    for item in json.loads((args.output/'frames.json').read_text()):
        path = args.output / (item['frame']+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['file_sha256']
        with np.load(path) as raw:
            depth = raw['depth_mm'].astype(float) / 1000.
        depth[depth == 0] = np.nan
        intrinsics = [item['camera'][k] for k in ('fx_px', 'fy_px', 'cx_px', 'cy_px')]
        prediction = estimate_entry(depth, *intrinsics, diagnostic_unanchored=True)
        errors = {key: prediction[key] - item['expected_'+key] if prediction[key] is not None
                  and item['terrain'] != 'flat' else None
                  for key in ('distance_m', 'normal_heading_deg','center_m')}
        rows.append({k:v for k,v in item.items() if k != 'camera'} | dict(prediction=prediction, error=errors))
    digest = hashlib.sha256((ROOT / 'src/g1stairs/geometry/entry_edge.py').read_bytes()).hexdigest()
    (args.output / 'results.json').write_text(json.dumps(dict(estimator_sha256=digest, frames=rows),
                                                         indent=2, allow_nan=False)+'\n')


def evaluate_legacy(args):
    from g1stairs.geometry.surfaces import MeasurementOptions, measure_surfaces
    rows = []
    for item in json.loads((args.output / 'frames.json').read_text()):
        # Match the original ascending diagnostic algorithm. Select the target
        # first surface by observed XY coverage only after inference.
        if item['terrain'] != 'stairs':
            continue
        with np.load(args.output / (item['frame'] + '.npz')) as raw:
            d = raw['depth_mm'].astype(float) / 1000.
        d[d == 0] = np.nan
        c = item['camera']
        v, u = np.indices(d.shape)
        optical = np.stack(((u-c['cx_px'])*d/c['fx_px'], (v-c['cy_px'])*d/c['fy_px'], d), axis=-1)
        points = optical @ np.asarray(c['rotation_to_world']).T + c['translation_world_m']
        measured = measure_surfaces(points, c['translation_world_m'], 0., MeasurementOptions())
        matched = []
        for face in measured['treads']:
            xy = (.5 + np.array(face['observed_cells'])) * measured['grid_m']
            inside = (xy[:,0] >= .85) & (xy[:,0] < .85 + item['going_m']) & (np.abs(xy[:,1]) < .65)
            if np.mean(inside) > .5:
                matched.append(face)
        best = max(matched, key=lambda f: f['horizontal_sample_count'], default={})
        rows.append(dict(frame=item['frame'], first_patch_z_m=best.get('z_m'),
                         front=best.get('edges', {}).get('front')))
    (args.output / 'legacy-first-riser.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('render', 'evaluate', 'evaluate-legacy'))
    p.add_argument('output', type=Path)
    p.add_argument('--assets', type=Path, default=prepare_g1_edu.ASSETS)
    p.add_argument('--urdf', type=Path, default=prepare_g1_edu.URDF)
    p.add_argument('--split', choices=('development', 'heldout'), default='development')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {'render': render, 'evaluate': evaluate, 'evaluate-legacy': evaluate_legacy}[args.action](args)
