"""Compare verified one-update policy changes at the two physically measured lane layouts."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
SPEC = dict(mode="random-speed-entry-v3", seed=31001, rollout=0)
LAYOUT = dict(control="legacy", compact="compact-yz-v1")
RULE = "impact-free-balanced-route-slip-material-v4"
VERIFY = runpy.run_path(str(HERE.parent / "material" / "online.py"))["verify"]
VERIFY_FINISH = runpy.run_path(str(HERE / "finish.py"))["evidence"]
VERIFY_STEP = runpy.run_path(str(HERE.parent / "check_update.py"))["verify"]


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, doc):
    if path.exists():
        if json.loads(path.read_bytes()) != doc:
            raise ValueError(f"Existing report differs: {path}")
        return
    with path.open("x") as out:
        json.dump(doc, out, indent=2, allow_nan=False)
        out.write("\n")


def declared_native(training, update):
    files = list((training / "curriculum-evaluations" / SPEC["mode"]).glob(f"{update:08d}-*.json"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one native v3 panel for {training} update {update}; got {files}")
    native = json.loads(files[0].read_bytes())
    if native["ppo_updates"] != update or native["command_experiment"] != SPEC or native["trials"] != 75:
        raise ValueError("Wrong native completion record")
    receipt = training / "partial-traces" / native["raw"]["receipt_path"]
    if sha(receipt) != native["raw"]["receipt_sha256"]:
        raise ValueError("Wrong native receipt digest")
    return receipt


def control_or_compact(args, arm, update):
    training = getattr(args, arm)
    if arm == "control" and update == 287:
        selector = args.proofs / "selected-panel.json"
        record = json.loads(selector.read_bytes())
        return Path(record["receipt"])
    return declared_native(training, update)


def independently_score(path, arm, update, outdir):
    artifact = outdir / f"{arm}-{update}.json"
    manifest = json.loads(path.read_bytes())
    if manifest["status"] != "recorded" or manifest["gait_rule_id"] != RULE or manifest["seed"] != 31001:
        raise ValueError(f"Unexpected frozen {arm} checkpoint rule or seed")
    checkpoint = Path(manifest["checkpoint_path"])
    if sha(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("Frozen model digest mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["progress"]["ppo_updates"] != update:
        raise ValueError("Checkpoint update number differs from recorded evaluation")
    if not all(
        r["course_geometry"]["collider_geometry"]["lane_layout"] == LAYOUT[arm]
        and r["course_geometry"]["command_experiment"] == SPEC
        for r in manifest["lanes"]
    ):
        raise ValueError("Unmatched coordinate layout or external commands")
    if artifact.exists():
        score = json.loads(artifact.read_bytes())
        if score["receipt_sha256"] != sha(path) or score["dataset_sha256"] != sha(
            path.parent / manifest["dataset"]["path"]
        ):
            raise ValueError("Existing audit belongs to another dataset")
    else:
        score = VERIFY(path)
        score["independent_finish_local_coordinates"] = VERIFY_FINISH(path)
        (lane,) = [
            r for r in manifest["lanes"] if (r["course"], r["rise_m"], r["going_m"]) == ("up", 0.05, 0.26)
        ]
        support = lane["support"]
        guard = support["forbidden_contact"]
        local_point = None
        if guard:
            local_point = (np.array(guard["point_w"]) - [0.0, lane["lane_world_y_m"], 0.0]).tolist()
        score["focus_witness"] = dict(
            slot=lane["slot"],
            outcome=lane["outcome"],
            accepted_ticks=lane["accepted_ticks"],
            recorded_contact=guard,
            local_contact_xyz_m=local_point,
            slip_witness=support["slip_violation"],
            max_loaded_burst_mm=[1000 * v for v in support["slip_max_contiguous_path_m"]],
            max_loaded_burst_ms=[1000 * v for v in support["slip_max_contiguous_s"]],
            ordered_ascent=support["ascent_levels"],
            stable_hold_s=support["stopped_s"],
        )

        score.update(ppo_update=update, physical_layout=LAYOUT[arm], optimizer_steps_during_evaluation=0)
        save(artifact, score)
    return score


@cache
def command_data(receipt_path):
    receipt = Path(receipt_path)
    manifest = json.loads(receipt.read_bytes())
    with np.load(receipt.parent / manifest["dataset"]["path"], allow_pickle=False) as z:
        s, t, c = (z["action_" + k] for k in ("slot", "episode_tick", "requested_command"))
        ds, dt = z["depth_slot"], z["depth_exposure_tick"]
        if not np.array_equal(s[t == 0], np.arange(75)) or not np.array_equal(ds[dt == 0], np.arange(75)):
            raise ValueError("Expected one initial policy and camera observation per lane")
        body = z["action_body_history"][t == 0]
        depth = z["depth_processed"][dt == 0]
    states = {}
    for field in ("root", "foot_pose", "torso_pose", "q", "dq", "torque"):
        value = np.asarray([r["initial_state"][field] for r in manifest["lanes"]], dtype=np.float64)
        if field in ("root", "foot_pose", "torso_pose"):
            y = np.asarray([r["lane_world_y_m"] for r in manifest["lanes"]], dtype=np.float64)
            value[..., 1] -= y[:, None] if field == "foot_pose" else y
        states[field] = value
    return [(t[s == i], c[s == i]) for i in range(75)], body, depth, states


def paired_trials(old, new):
    a, body_a, depth_a, pose_a = command_data(old["receipt"])
    b, body_b, depth_b, pose_b = command_data(new["receipt"])
    count = 0
    for i, ((ta, ca), (tb, cb)) in enumerate(zip(a, b, strict=True)):
        n = min(len(ta), len(tb))
        if not n or not np.array_equal(ta[:n], tb[:n]) or not np.array_equal(ca[:n], cb[:n]):
            raise ValueError(f"Mismatched requested operator speed on slot {i}")
        count += n
    changes = Counter()
    flips = Counter()
    equal_settings = 0
    for left, right in zip(old["cells"], new["cells"], strict=True):
        keys = ("slot", "course", "rise_m", "going_m")
        if any(left[k] != right[k] for k in keys):
            raise ValueError("Mismatched physical condition pairs")
        equal_settings += 1
        changes[f"{left['outcome']} -> {right['outcome']}"] += 1
        flips[f"{left['first_collision']} -> {right['first_collision']}"] += 1
    return dict(
        matching_conditions=equal_settings,
        initial_local_state_max_absolute_delta={
            k: float(np.max(abs(pose_a[k] - pose_b[k]))) for k in pose_a
        },
        first_actor_body_max_absolute_delta=float(np.max(abs(body_a - body_b))),
        first_depth_processed_max_absolute_delta=float(np.max(abs(depth_a - depth_b))),
        requested_commands_exact_on_common_steps=count,
        first_collision_transition_counts=dict(flips),
        terminal_transition_counts=dict(changes),
    )


def verify_training_setup(training, proofs):
    manifests = [json.loads((getattr(training, arm) / "manifest.json").read_bytes()) for arm in LAYOUT]
    config_fields = (
        "hyperparameters",
        "env_yaml_sha256",
        "seed",
        "gait_rule_id",
        "material_phase",
        "joints",
        "live_joint_axes",
    )
    if any(manifests[0][key] != manifests[1][key] for key in config_fields):
        raise ValueError("The parent and compact physics/control configuration differ outside placement")
    native, compact = [json.loads(Path(proofs[arm]["episode_receipt"]).read_bytes()) for arm in LAYOUT]
    if native["checkpoint_sha256"] != compact["checkpoint_sha256"] or native["seed"] != compact["seed"]:
        raise ValueError("The sampled rollout source weights or generator seed differ")
    courses = ["slot", "course", "rise_m", "going_m"]
    if not all(
        all(a[k] == b[k] for k in courses)
        and a["course_geometry"]["command_experiment"] == b["course_geometry"]["command_experiment"]
        for a, b in zip(native["lanes"], compact["lanes"], strict=True)
    ):
        raise ValueError("The two sampled slots or random speed protocols differ")
    reset_equal = native["reset_metadata"]["reset_deltas"] == compact["reset_metadata"]["reset_deltas"]
    spec = native["lanes"][0]["course_geometry"]["command_experiment"]
    if not reset_equal or spec != {**SPEC, "rollout": 287}:
        raise ValueError("The training perturbations or command rollout seed differ")
    return dict(
        matching_manifest_fields=list(config_fields),
        hyperparameters=manifests[0]["hyperparameters"],
        matching_sampled_course_slots=len(native["lanes"]),
        shared_286_checkpoint=native["checkpoint_sha256"],
        training_command=spec,
        paired_training_reset_deltas_exact=reset_equal,
    )


def summarize(outdir, results, training_proof, setup):
    summary = {}
    for arm, (before, after) in results.items():
        a, b = [p["first_contact_and_trajectories"] for p in (before, after)]
        keys = (
            "attempts",
            "reached",
            "first_collision",
            "first_stable",
            "four_ascent",
            "four_descent",
            "safe_completions",
            "mean_return",
        )
        summary[arm] = dict(
            metrics={k: {"before": a[k], "after": b[k]} for k in keys},
            course=[p["course_results"] for p in (before, after)],
            focused_up=[p["up_5cm_26cm"] for p in (before, after)],
            focused_up_witness=[p["focus_witness"] for p in (before, after)],
            causes=[p["first_contact_and_trajectories"]["terminal_causes"] for p in (before, after)],
            update=training_proof[arm],
            strict_receipts=[p["receipt_sha256"] for p in (before, after)],
            strict_datasets=[p["dataset_sha256"] for p in (before, after)],
            behavior=[p["behavior_policy_sha256"] for p in (before, after)],
            **paired_trials(before, after),
        )
    pa, pb = [training_proof[arm] for arm in ("control", "compact")]
    if (
        pa["parent_sha256"] != pb["parent_sha256"]
        or results["control"][0]["behavior_policy_sha256"]
        != results["compact"][0]["behavior_policy_sha256"]
    ):
        raise ValueError("The two layouts did not share an identical PPO 286 parent")
    for arm, (old, new) in results.items():
        p = training_proof[arm]
        if [p["parent_sha256"], p["child_sha256"]] != [old["checkpoint_sha256"], new["checkpoint_sha256"]]:
            raise ValueError("The two evaluated checkpoint digests do not match the physical PPO step")
    save(
        outdir / "comparison.json",
        dict(
            guard=RULE,
            training_setup=setup,
            seed=31001,
            rollout=0,
            update_pair=[286, 287],
            cross_layout_paired=[
                paired_trials(results["control"][i], results["compact"][i]) for i in range(2)
            ],
            per_layout=summary,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("control", "compact", "proofs", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("arm", choices=(*LAYOUT, "both"))
    p.add_argument("update", type=int, choices=(286, 287))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.arm != "both":
        path = control_or_compact(args, args.arm, args.update)
        independently_score(path, args.arm, args.update, args.output)
    else:
        results = {}
        proof = {}
        for arm in LAYOUT:
            results[arm] = [
                independently_score(control_or_compact(args, arm, i), arm, i, args.output)
                for i in (286, 287)
            ]
            paths = [
                Path(json.loads(Path(item["receipt"]).read_bytes())["checkpoint_path"])
                for item in results[arm]
            ]
            training = getattr(args, arm)
            proof[arm] = VERIFY_STEP(*paths, training, RULE)
            save(args.output / f"{arm}-update.json", proof[arm])
        summarize(args.output, results, proof, verify_training_setup(args, proof))
