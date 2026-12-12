# Author: Codex (IIC)
"""Verify historical sampled slip outcomes using the compact target-lane raw physics archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_slip import DT, LoadedFootSlip


def validate_source(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Checksum mismatch at {path}')


def pack(rows, output):
    """Use the original receipt/NPZ path from each replay-map row. Preserve array dtypes."""
    bundle = {}
    for row in rows:
        receipt = Path(row['receipt'])
        dataset = Path(row['dataset'])
        validate_source(receipt, row['receipt_sha256'])
        validate_source(dataset, row['dataset_sha256'])
        meta = json.loads(receipt.read_text())
        lane = meta['lanes'][row['slot']]
        with np.load(dataset, allow_pickle=False) as source:
            physics = source['physics_slot'] == row['slot']
            contact = source['contact_slot'] == row['slot']
            add = {}
            for key in ('foot_pose', 'foot_vel'):
                initial = lane['initial_state'][key]
                history = source['physics_' + key][physics]
                add[key] = np.concatenate([np.asarray(initial, dtype=history.dtype)[None], history])
            add['tick'] = source['contact_accepted_tick'][contact]
            add['foot'] = source['contact_sensor_id'][contact]
            add['point'] = source['contact_points'][contact]
            add['surface'] = source['contact_surface_id'][contact]
            add['surface_names'] = np.asarray(meta['surface_names'])
            add['threshold_n'] = lane['support']['support_threshold_n']
            add['expected_tick'] = lane['support']['slip_violation']['accepted_tick']
            add['original_top_load_force_speed'] = source['physics_foot_surface_load'][physics,:,:,1:].sum(axis=2)
        bundle.update({f"{row['rollout']:04}_{k}":v for k,v in add.items()})
    np.savez_compressed(output, **bundle)


def rotate(poses):
    return Rotation.from_quat(poses[:, [4, 5, 6, 3]])


def analyze(arc, row):
    def field(name):
        return arc[f"{row['rollout']:04}_{name}"]
    points = field('point')
    feet = field('foot')
    mask = (points[:, 0] > 0) & (points[:, 6] >= MIN_TOP_NORMAL_Z) & (feet < 2)
    ticks = field('tick')[mask]
    feet = feet[mask]
    points = points[mask]
    force, world, normals = points[:, 0], points[:, 1:4], points[:, 4:7]
    pose = field('foot_pose')
    velocity = field('foot_vel')
    before, after = pose[ticks-1, feet], pose[ticks, feet]
    v0, v1 = velocity[ticks-1, feet], velocity[ticks, feet]
    # Native PhysX twist/lever-arm arithmetic uses float32. Pose differencing uses float64.
    prior_twist = v0[:, :3] + np.cross(v0[:, 3:], world - before[:, :3])
    post_twist = v1[:, :3] + np.cross(v1[:, 3:], world - after[:, :3])
    world64 = world.astype('f8')
    local = rotate(after).inv().apply(world64 - after[:, :3])
    previous_world = before[:, :3] + rotate(before).apply(local)
    finite_difference = (world64 - previous_world) / DT
    load = np.zeros((len(pose) - 1, 2))
    np.add.at(load, (ticks-1, feet), force)
    reference = field('original_top_load_force_speed')
    np.testing.assert_allclose(load, reference[:, :, 0], atol=1e-5, rtol=1e-7)
    witnesses = []
    for name, vectors in [('prior', prior_twist), ('post', post_twist), ('finite', finite_difference)]:
        projection = (vectors*normals).sum(axis=1)
        speed = np.linalg.norm(vectors - projection[:,None]*normals, axis=1)
        weighted = np.zeros_like(load)
        np.add.at(weighted, (ticks-1, feet), speed.astype('f8')*force.astype('f8'))
        if name == 'prior':
            np.testing.assert_allclose(weighted, reference[:, :, 1], atol=1e-5, rtol=1e-6)
        rule = LoadedFootSlip()
        threshold = float(field('threshold_n'))
        for i in range(len(load)):
            rule.observe(i+1, load[i], weighted[i], threshold)
        witnesses.append(rule.witness)
    prior, post, finite = witnesses
    assert prior['accepted_tick'] == row['terminal_tick'] == int(field('expected_tick'))
    assert prior['foot'] == row['old_first_implicated_foot']
    assert (post or {}).get('foot') == row['post_foot']
    assert (finite or {}).get('foot') == row['finite_foot']
    label = {(True,True): 'both', (True,False): 'post_only', (False,True): 'displacement_only', (False,False): 'neither'}[bool(post),bool(finite)]
    assert row['full_class'] == label
    return label


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('replay_map', type=Path)
    cli.add_argument('bundle', type=Path)
    cli.add_argument('--pack', action='store_true', help='read full live archives and create a portable compressed bundle')
    args = cli.parse_args()
    rows = json.loads(args.replay_map.read_text())
    if args.pack:
        pack(rows, args.bundle)
    with np.load(args.bundle, allow_pickle=False) as archive:
        result = Counter(analyze(archive, row) for row in rows)
    assert len(rows) == 94
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
