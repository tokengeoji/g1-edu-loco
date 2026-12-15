"""Quantify PPO 275 fixed-panel reset inputs and outcomes on byte-matched lanes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_ppo_recovery_trial import grade_pair
from simulation.isaaclab.stair_train import file_digest, replace_json


def first_inputs(panel):
    proof = json.loads((panel / "verified.json").read_text())
    receipt = Path(proof["receipt"])
    meta = json.loads(receipt.read_text())
    raw = receipt.parent / meta["dataset"]["path"]
    if file_digest(receipt) != proof["receipt_sha256"] or file_digest(raw) != proof["dataset_sha256"]:
        raise ValueError("Underlying initial images differ from the verified archive")
    with np.load(raw, allow_pickle=False) as data:
        frame_indices = np.flatnonzero(data["depth_exposure_tick"] == 0)
        action_indices = np.flatnonzero(data["action_episode_tick"] == 0)
        for indices, label in ((frame_indices, "depth"), (action_indices, "action")):
            if not np.array_equal(data[label+"_slot"][indices], np.arange(75)):
                raise ValueError("Unexpected initial lane ordering")
        processed = data["depth_processed"][frame_indices]
        axial = data["depth_raw_axial_m"][frame_indices]
        ids = data["action_depth_history_frame_ids"][action_indices]
        clocks = data["action_depth_history_frame_ticks"][action_indices]
        if not (np.all(ids == data["depth_frame_id"][frame_indices, None]) and np.all(clocks == 0)):
            raise ValueError("Initial histories require more than the reset exposure")
        recorded = data["action_depth_history_sha256"][action_indices]
        for image, frames, fingerprint in zip(processed, ids, recorded, strict=True):
            history = np.repeat(image[None], len(frames), axis=0)
            if sha256(history.tobytes(order="C")).digest() != fingerprint.tobytes():
                raise ValueError("Numeric tensor does not match the inference-time history hash")
        return dict(processed=processed, axial=axial, body=data["action_body_history"][action_indices],
                    command=data["action_command"][action_indices], action=data["action_raw_action"][action_indices],
                    depth_hash=recorded)


def count_lanes(lanes):
    by_arm = {}
    for arm in ("control", "adaptive"):
        cells = [lane[arm] for lane in lanes]
        by_arm[arm] = dict(attempts=len(cells), reached=sum(c["first_stair_observed"] for c in cells),
                           first_collisions=sum(c["first_collision"] for c in cells),
                           stable_first=sum(c["stable_first_support"] for c in cells),
                           safe=sum(c["safe_complete"] for c in cells),
                           terminals=dict(Counter(c["outcome"] for c in cells)))
    return by_arm


def inspect_inputs(scores, left, right):
    diff = left["processed"].astype(np.float64) - right["processed"]
    equal = np.all(left["depth_hash"] == right["depth_hash"], axis=1)
    if not np.array_equal(equal, np.all(diff == 0, axis=(1, 2))):
        raise ValueError("Initial image parity disagrees with hashes")
    body = np.all(left["body"] == right["body"], axis=1)
    commands = np.all(left["command"] == right["command"], axis=1)
    action_delta = np.abs(left["action"] - right["action"])
    if not (body.all() and commands.all() and scores["initial_matches"]["initial_depth_sha256"] == int(equal.sum())
            and scores["initial_matches"]["initial_physics_sha256"] == scores["initial_matches"]["config_sha256"] == 75):
        raise ValueError("Initial robot, course, command, or depth fingerprints disagree")
    a, b = left["axial"][:,18:,16:48], right["axial"][:,18:,16:48]
    common = np.isfinite(a) & np.isfinite(b)
    mask_flips = np.isfinite(a) != np.isfinite(b)
    finite_diff = (a.astype(np.float64) - b)[common]
    changed_masks = mask_flips.any(axis=(1,2))
    bound = 2.5  # Official model's normalized camera far plane.
    def raw_crop_to_actor(crop):
        # Match VectorStairInputs.capture, including the float32 transport rounding.
        mm = (np.rint(crop.astype(np.float64)/.001)*.001).astype(np.float32)
        filled = np.minimum(np.nan_to_num(mm, nan=bound), bound).astype(np.float64)
        kernel = np.exp(-.5*np.arange(-1,2,dtype=np.float64)**2)
        kernel /= kernel.sum()
        image = filled
        for axis,padding in ((1,((0,0),(1,1),(0,0))), (2,((0,0),(0,0),(1,1)))):
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(image,padding,mode="reflect"),3,axis=axis)
            image = windows @ kernel
        return mm, (image/bound).clip(0.,1.).astype(np.float32)
    qa, pa = raw_crop_to_actor(a)
    qb, pb = raw_crop_to_actor(b)
    reconstruction_error = max(float(np.abs(pa-left["processed"]).max()), float(np.abs(pb-right["processed"]).max()))
    if reconstruction_error > np.finfo(np.float32).eps:
        raise ValueError("Source crop does not explain the initial actor input")
    squared = np.square(diff)
    lanes = scores["paired_lanes"]
    subsets = {}
    for label, use in (("same_initial_image", equal), ("different_initial_image", ~equal)):
        selected = [lane for lane in lanes if use[lane["slot"]]]
        subsets[label] = {course:count_lanes([r for r in selected if course == "all" or r["course"] == course])
                          for course in ("all", "up", "down", "continuous")}
    return dict(initial_body_equal=int(body.sum()), initial_command_equal=int(commands.sum()),
                initial_action_equal=int((action_delta == 0).all(axis=1).sum()),
                initial_action_max_abs=float(action_delta.max()),
                initial_action_max_abs_on_matching_inputs=float(action_delta[equal].max()) if equal.any() else None,
                exact_initial_image_slots=np.flatnonzero(equal).tolist(),
                total_unique_processed_pixels=diff.size, changed_processed_pixels=int(np.count_nonzero(diff)),
                max_abs_normalized=float(np.max(abs(diff))), rms_normalized=float(np.sqrt(squared.mean())),
                rms_changed_lanes_normalized=(float(np.sqrt(squared[~equal].mean())) if (~equal).any() else None),
                max_abs_normalized_without_crop_mask_flips=float(np.abs(diff[~changed_masks]).max()),
                cpu_crop_reconstruction_max_abs_normalized=reconstruction_error,
                crop_finite_both_quantized_mm_changed=int((qa[common] != qb[common]).sum()),
                crop_raw_finite_both_pixels=int(common.sum()), crop_validity_mask_flips=int(mask_flips.sum()),
                crop_lanes_with_validity_mask_flips=np.flatnonzero(mask_flips.any(axis=(1,2))).tolist(),
                crop_finite_both_changed=int(np.count_nonzero(finite_diff)),
                crop_finite_both_max_abs_m=float(np.max(abs(finite_diff))),
                subset_outcomes=subsets,
                per_lane=[dict(slot=i, initial_image_equal=bool(equal[i]), processed_changed=int(np.count_nonzero(d)),
                               processed_max_abs=float(np.abs(d).max()), processed_rms=float(np.sqrt(np.square(d).mean())),
                               crop_validity_mask_flips=int(mask_flips[i].sum())) for i,d in enumerate(diff)])


def compare(root, *, include_repeat):
    archived = json.loads((root/"frozen-optimizer-275.json").read_text())
    native, adaptive = archived["control"]["provenance"], archived["adaptive"]["provenance"]
    paths = dict(control=root/"archived-primary-275", adaptive=root/"frozen-adaptive-275")
    images = {name:first_inputs(path) for name,path in paths.items()}
    report = {"archived_vs_adaptive": inspect_inputs(archived, images["control"], images["adaptive"])}
    if include_repeat:
        replay = root/"frozen-control-275"
        panels = dict(control=(replay,native["checkpoint_sha256"]), adaptive=(paths["adaptive"],adaptive["checkpoint_sha256"]))
        pair = grade_pair(panels, strict_initial=False)
        if pair["control"]["provenance"]["rollout"] != native["rollout"] or pair["control"]["provenance"]["seed"] != native["seed"]:
            raise ValueError("Repeated native panel changed seed or rollout")
        repeat_inputs = first_inputs(replay)
        report["repeated_vs_adaptive"] = inspect_inputs(pair, repeat_inputs, images["adaptive"])
        native_repeat = grade_pair(dict(control=(paths["control"],native["checkpoint_sha256"]),
                                        adaptive=(replay,native["checkpoint_sha256"])), strict_initial=False)
        report["archived_vs_repeated"] = inspect_inputs(native_repeat, images["control"], repeat_inputs)
        report["archived_vs_repeated"]["arm_names"] = dict(control="archived primary", adaptive="isolated repeated primary")
        replace_json(root/"frozen-optimizer-repeat-275.json", pair)
    replace_json(root/("frozen-initial-all-275.json" if include_repeat else "frozen-initial-archive-275.json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-repeat", action="store_true")
    args = parser.parse_args()
    compare(args.output.resolve(), include_repeat=args.include_repeat)
