# Author: Codex (IIC)
"""Pin an official PPO rollout and fit a matched, teacher-free PPO comparison."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer
from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, command_protocol
from simulation.isaaclab.stair_departure_lip_reward import analyze_departure_impulses, analyze_rear_departure_cost
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_official import MODE
from simulation.isaaclab.stair_safe_step_archive import first_support_timing, recorded_episode
from simulation.isaaclab.stair_safe_step_train import analyze_archive, assign_rewards, rollout_gae
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_train import (
    EPOCHS, GAIT_RULE_ID, MINIBATCHES, PPO_BACKTRACK_FACTOR, PPOUpdateRejected, TARGET_KL,
    atomic_write, make_critic, ppo_update, replace_json, sync_directory,
)
from simulation.isaaclab.stair_verification import actor_digest
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def capture(training, dest, *, parent=None, rollout=1):
    if rollout < 1 or (rollout != 1 and parent is None):
        raise ValueError("A later rollout requires its immutable source checkpoint")
    dest.mkdir(parents=True, exist_ok=True)
    ck = parent if parent is not None else training / "checkpoint-0000.pt"
    sample = dest / f"rollout-{rollout:04d}.npz"
    if not sample.exists():
        # Atomic rolling updates may advance between lookup and inspection. Verify
        # the pinned inode before assigning the permanent rollout name.
        with TemporaryDirectory(dir=dest) as tmp:
            candidate = Path(tmp) / sample.name
            os.link(training / "rolling/samples.npz", candidate)
            with np.load(candidate, allow_pickle=False) as data:
                if int(data["rollout_index"]) != rollout:
                    raise ValueError("Requested rollout is not in the rolling slot")
            try:
                os.link(candidate, sample)
                sync_directory(dest)
            except FileExistsError:
                pass
    with np.load(sample, allow_pickle=False) as data:
        if int(data["rollout_index"]) != rollout:
            raise ValueError("Requested rollout was not captured")
        batch = {key: data[key] for key in ("slot", "episode_tick", "accepted_tick", "raw_action", "body_history", "depth_history")}
    manifest = json.loads((training / "manifest.json").read_text())
    seed = manifest["seed"]
    parent_sha = file_sha256(ck)
    matches = []
    for p in (training / "partial-traces/all-rollouts").glob("*/receipt.json"):
        raw = json.loads(p.read_text())
        if raw["run_id"] == f"{training.parent.name}/rollout-{rollout:08d}-primary" and raw["checkpoint_sha256"] == parent_sha:
            matches.append((p, raw))
    if len(matches) != 1:
        raise ValueError("Need one sealed official rollout from the exact parent checkpoint")
    receipt, raw = matches[0]
    physics = receipt.with_name(raw["dataset"]["path"])
    p = torch.load(ck, map_location="cpu", weights_only=True)
    source = p["progress"]
    curriculum = source.get("training_command_curriculum")
    mode = curriculum["mode"] if curriculum else OPERATOR_CLOCK_PROTOCOL
    command = dict(mode=mode, seed=seed, rollout=rollout) if curriculum else None
    if (raw["policy_mode"] != "ppo_sample" or raw["status"] != "recorded" or len(raw["lanes"]) != 75
            or raw["seed"] != seed or raw["gait_rule_id"] != SAFE_GAIT_RULE_ID or not all(
                lane["course_geometry"]["command_protocol"] == mode
                and lane["course_geometry"].get("command_experiment") == command for lane in raw["lanes"])
            or file_sha256(receipt) != receipt.parent.name or file_sha256(physics) != raw["dataset"]["sha256"]):
        raise ValueError("Invalid official rollout evidence")
    with np.load(physics, allow_pickle=False) as archive:
        lookup = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(archive["action_slot"], archive["action_episode_tick"]))}
        indices = [lookup[(s, t)] for s, t in zip(batch["slot"], batch["episode_tick"])]
        for key in ("raw_action", "body_history", "accepted_tick"):
            if not np.array_equal(batch[key], archive["action_" + key][indices]):
                raise ValueError(f"Saved PPO {key} does not match recorded inference")
        hashes = archive["action_depth_history_sha256"][indices]
        if any(sha256(img.tobytes()).digest() != digest.tobytes() for img, digest in zip(batch["depth_history"], hashes)):
            raise ValueError("PPO depth does not match actual inference")
    moments = {int(s["step"]) for s in p["optimizer"]["state"].values()}
    if (source.get("initialization_mode") != MODE or source["rollouts_attempted"] + 1 != rollout
            or moments != ({source["optimizer_steps"]} if source["optimizer_steps"] else set())
            or (rollout == 1 and source["optimizer_steps"])
            or actor_digest(dict(p["mean_policy"], raw_action_log_std=p["log_std"])) != raw["behavior_policy_sha256"]):
        raise ValueError("Parent weights, Adam moments or rollout counter disagree with the recorded policy")
    origin_dir = training / "initialization-evidence" if manifest.get("material_phase") else training
    provenance = origin_dir / "checkpoint-0000.provenance.json"
    source_zero = json.loads(provenance.read_text())
    lineage_sha = file_sha256(origin_dir / "checkpoint-0000.pt")
    if (source_zero["checkpoint_sha256"] != lineage_sha
            or source_zero["official_initialization"] != manifest["official_initialization"]):
        raise ValueError("Bootstrap provenance disagrees with the run manifest or checkpoint")
    result = dict(initialization_provenance_sha256=file_sha256(provenance), provenance_path=str(provenance),
                  parent_path=str(ck), parent_sha256=parent_sha, sample_path=str(sample), sample_sha256=file_sha256(sample),
                  receipt_path=str(receipt), receipt_sha256=file_sha256(receipt), dataset_sha256=file_sha256(physics),
                  rollout=rollout, parent_ppo_updates=source["ppo_updates"], parent_optimizer_steps=source["optimizer_steps"],
                  landmark_checkpoint_sha256=lineage_sha, transitions=len(indices), lanes=len(raw["lanes"]), physics_seed=seed,
                  manifest_path=str(training / "manifest.json"), manifest_sha256=file_sha256(training / "manifest.json"),
                  behavior_policy_sha256=raw["behavior_policy_sha256"], reset_deltas=raw["reset_metadata"]["reset_deltas"],
                  verified_columns=["slot", "episode_tick", "accepted_tick", "raw_action", "body_history", "depth_history"],
                  outcomes=dict(Counter(l["outcome"] for l in raw["lanes"])))
    replace_json(dest / "capture.json", result)
    return result


def actor_trace_batch(batch, lane_count, treatment_lambda):
    """Change only the policy advantage; verify the original value target and rollout reconstruction."""
    if not math.isfinite(treatment_lambda) or not 0 <= treatment_lambda <= 1 or treatment_lambda == .95:
        raise ValueError("Treatment actor lambda must be in [0, 1] and different from the control (.95)")
    original, target = rollout_gae(batch, batch["reward"], lane_count, .95)
    torch.testing.assert_close(original, batch["advantage"], rtol=0, atol=0)
    torch.testing.assert_close(target, batch["returns"], rtol=0, atol=0)
    treatment, _ = rollout_gae(batch, batch["reward"], lane_count, treatment_lambda)
    return dict(batch, advantage=treatment)


def without_approach_credit(batch, receipt):
    """Replay the weighted physics rewards and remove only the approach term."""
    raw = json.loads(receipt.read_text())
    data = receipt.parent / raw["dataset"]["path"]
    if file_sha256(data) != raw["dataset"]["sha256"]:
        raise ValueError("The reward archive no longer matches its receipt")
    names = raw["reward_names"]
    lanes = raw["lanes"]
    if any(lane["course_geometry"]["reward_weights"]["approach"] != .25 for lane in lanes):
        raise ValueError("Expected the original approach weight in all lanes")
    with np.load(data, allow_pickle=False) as archive:
        physics_keys = list(zip(archive["action_slot"], archive["action_episode_tick"], strict=True))
        slots = batch["slot"].cpu().tolist()
        keys = list(zip(slots, batch["episode_tick"].cpu().tolist(), strict=True))
        lookup = {key: i for i, key in enumerate(physics_keys)}
        if len(lookup) != len(physics_keys) or len(set(keys)) != len(keys) or set(keys) != set(lookup):
            raise ValueError("Archived actions and PPO samples do not match one-to-one")
        rows = [lookup[key] for key in keys]
        if not np.array_equal(archive["action_accepted_tick"][rows], batch["accepted_tick"].cpu().numpy()):
            raise ValueError("The accepted physical intervals differ")
        terms = archive["action_reward_terms"][rows]
    if terms.shape != (len(rows), len(names)) or not np.isfinite(terms).all():
        raise ValueError("Invalid recorded reward terms")
    # Add columns in the same order as the simulator's sum(terms.values()).
    original = sum(terms.T)
    reward = batch["reward"]
    torch.testing.assert_close(reward.new_tensor(original), reward, atol=0, rtol=0)
    advantage, target = rollout_gae(batch, reward, len(lanes), .95)
    torch.testing.assert_close(advantage, batch["advantage"], atol=0, rtol=0)
    torch.testing.assert_close(target, batch["returns"], atol=0, rtol=0)
    index = names.index("approach")
    approach = terms[:, index]
    if (approach < 0).any() or not np.any(approach > 0):
        raise ValueError("Expected observed positive approach credit")
    adjusted = reward.new_tensor(sum(terms[:, i] for i in range(len(names)) if i != index))
    adv, ret = rollout_gae(batch, adjusted, len(lanes), .95)
    slots = np.array(slots)
    credits = np.bincount(slots, weights=approach, minlength=len(lanes))
    evidence = [dict(slot=lane["slot"], course=lane["course"], outcome=lane["outcome"],
                     ordered_levels=lane["support"]["ascent_levels"] + lane["support"]["descent_levels"],
                     approach_credit=float(credits[lane["slot"]])) for lane in lanes]
    return dict(batch, reward=adjusted, advantage=adv, returns=ret), evidence


def ordered_landing_events(receipt):
    """Award a single extra half point when the first legal foothold precedes any farther tread contact."""
    record, path, receipt_sha = recorded_episode(receipt)
    names = record["surface_names"]
    first = names.index("iic_tread_1")
    farther = [i for i, name in enumerate(names)
               if i != first and name.startswith(("iic_tread_", "iic_down_tread_"))]
    events = []
    with np.load(path, allow_pickle=False) as archive:
        slots = archive["physics_slot"]
        ticks = archive["physics_accepted_tick"]
        loads = archive["physics_foot_surface_load"]
        for lane in record["lanes"]:
            take = slots == lane["slot"]
            lane_ticks, lane_loads = ticks[take], loads[take]
            times_key = "descent_support_times_s" if lane["course"] == "down" else "ascent_support_times_s"
            if not lane["support"].get(times_key):
                raise ValueError("Missing online foothold times for the physical reward replay")
            timing = first_support_timing(lane, lane_ticks, lane_loads[:, :, first, :], record["physics_dt_s"])
            tick = timing["tick"]
            early_contact = tick is not None and bool((lane_loads[lane_ticks <= tick][:, :, farther, 0] > 0).any())
            qualifies = tick is not None and not early_contact
            events.append(dict(slot=lane["slot"], course=lane["course"], rise_m=lane["rise_m"],
                               going_m=lane["going_m"], outcome=lane["outcome"], first_support=timing,
                               farther_contact_before_or_at_support=early_contact,
                               credit_tick=tick if qualifies else None, reward_delta=.5 if qualifies else 0.))
    return dict(archive_sha256=receipt_sha, dataset_sha256=record["dataset"]["sha256"],
                checkpoint_sha256=record["checkpoint_sha256"], lanes=events,
                reward_feature="first_ordered_landing", nonzero_episodes=sum(e["reward_delta"] > 0 for e in events),
                total_reward_delta=sum(e["reward_delta"] for e in events))


def fit(dest, landmark_receipt, device, minibatch_seed=73001, *, first_riser_deficit_only=False,
        departure_lip_impulse=False, treatment_lr_scale=None, actor_gae_lambda=None, remove_approach=False,
        first_ordered_landing=False, rear_departure_cost=False, all_support_ankle=False):
    """Start both arms from the saved policy and Adam state at every learning rate trial."""
    if GAIT_RULE_ID != SAFE_GAIT_RULE_ID or command_protocol() != OPERATOR_CLOCK_PROTOCOL:
        raise ValueError("The experiment requires the official command and safe-finish contract")
    capture = json.loads((dest / "capture.json").read_text())
    parent = Path(capture["parent_path"])
    sample = Path(capture["sample_path"])
    archive = Path(capture["receipt_path"])
    for p, expected in ((parent, capture["parent_sha256"]), (sample, capture["sample_sha256"]),
                        (archive, capture["receipt_sha256"])):
        if file_sha256(p) != expected:
            raise ValueError(f"Sealed A/B input changed at {p}")
    provenance_file = Path(capture.get("provenance_path", parent.parent / "checkpoint-0000.provenance.json"))
    expected_provenance_sha = capture.get("initialization_provenance_sha256")
    if expected_provenance_sha and expected_provenance_sha != file_sha256(provenance_file):
        raise ValueError("The original initialization provenance changed")
    provenance = json.loads(provenance_file.read_text())
    zero_sha = capture.get("landmark_checkpoint_sha256", capture["parent_sha256"])
    if provenance["checkpoint_sha256"] != zero_sha:
        raise ValueError("The bootstrap provenance no longer matches the run")
    if sum((first_riser_deficit_only, departure_lip_impulse, treatment_lr_scale is not None,
            actor_gae_lambda is not None, remove_approach, first_ordered_landing, rear_departure_cost, all_support_ankle)) > 1:
        raise ValueError("Select one isolated intervention")
    if all_support_ankle:
        events = None
        feature_inputs = {}
    elif rear_departure_cost:
        events = analyze_rear_departure_cost(archive)
        feature_inputs = {}
    elif first_ordered_landing:
        events = ordered_landing_events(archive)
        feature_inputs = dict(first_ordered_landing_bonus=.5)
    elif remove_approach:
        events = None
        feature_inputs = dict(control_approach_weight=.25, treatment_approach_weight=0.)
    elif actor_gae_lambda is not None:
        events = None
        feature_inputs = dict(control_actor_gae_lambda=.95, treatment_actor_gae_lambda=actor_gae_lambda,
                              shared_critic_target_gae_lambda=.95)
    elif treatment_lr_scale is not None:
        if not math.isfinite(treatment_lr_scale) or treatment_lr_scale <= 0 or treatment_lr_scale == 1:
            raise ValueError("Expected a finite, positive learning rate multiplier different from one")
        events = None
        feature_inputs = dict(treatment_lr_scale=treatment_lr_scale)
    elif departure_lip_impulse:
        events = analyze_departure_impulses(archive)
        feature_inputs = {}
    else:
        reference = json.loads(landmark_receipt.read_text())
        if reference["checkpoint_sha256"] != zero_sha:
            raise ValueError("Use physically measured sole landmarks from this run's original robot")
        landmarks = reference["toe_landmarks_foot_local_m"]
        primary = analyze_archive(archive, landmarks)
        replace_json(dest / "first-step-opportunities.json", primary)
        ascent_positives = sum(e["reward_delta"] > 0 and e["course"] != "down" for e in primary["lanes"])
        events = primary
        if first_riser_deficit_only or not ascent_positives:
            events = analyze_archive(archive, landmarks, deficit=True)
        feature_inputs = dict(landmark_receipt=str(landmark_receipt), landmark_receipt_sha256=file_sha256(landmark_receipt),
                              toe_local_m=landmarks, ascent_positive_opportunities=ascent_positives)
    if events is not None:
        replace_json(dest / "selected-reward-events.json", events)
        if not events["nonzero_episodes"]:
            raise ValueError("Preregistered training feature supplied zero reward on the matched cohort")
    with np.load(sample, allow_pickle=False) as npz:
        common = {k: torch.from_numpy(npz[k]).to(device) for k in npz.files if k != "rollout_index"}
    arms = ("control", "treatment")
    if all_support_ankle:
        from simulation.isaaclab.stair_ankle_reward_trial import all_support_batch
        manifest_path = Path(capture["manifest_path"])
        if file_sha256(manifest_path) != capture["manifest_sha256"]:
            raise ValueError("Changed joint specification in reward trial")
        manifest = json.loads(manifest_path.read_text())
        treatment, feature_inputs = all_support_batch(common, archive, manifest["joints"])
        if not feature_inputs["changed_reward_rows"]:
            replace_json(dest / "ankle-reward-no-change.json", feature_inputs)
            raise ValueError("The captured batch has zero changed ankle reward rows")
        batches = {"control": common, "treatment": treatment}
    elif remove_approach:
        treatment, credits = without_approach_credit(common, archive)
        feature_inputs["approach_credit_by_lane"] = credits
        batches = {"control": common, "treatment": treatment}
    elif actor_gae_lambda is not None:
        treatment = actor_trace_batch(common, capture["lanes"], actor_gae_lambda)
        difference = (common["advantage"] - treatment["advantage"]).abs()
        feature_inputs.update(changed_advantages=int(difference.count_nonzero()),
                              mean_abs_advantage_delta=float(difference.mean()), max_abs_advantage_delta=float(difference.max()))
        batches = {"control": common, "treatment": treatment}
    elif events is None:
        batches = dict.fromkeys(arms, common)
    else:
        batches = {name: assign_rewards(common, events["lanes"], name == "treatment") for name in arms}
    saved = torch.load(parent, weights_only=True, map_location="cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3 if device.type == "cpu" else 1)
    if all_support_ankle:
        from simulation.isaaclab.stair_ankle_reward_trial import first_policy_gradient
        feature_inputs["first_actor_gradient"] = first_policy_gradient(saved, common, treatment, minibatch_seed)
    rate = saved["optimizer"]["param_groups"][0]["lr"]
    attempts = []
    for trial in range(7):
        accepted = {}
        observations = {}
        for arm in arms:
            arm_rate = rate * treatment_lr_scale if arm == "treatment" and treatment_lr_scale is not None else rate
            net = StairMeanPolicy().to(device)
            critic = make_critic(device)
            net.load_state_dict(saved["mean_policy"])
            critic.load_state_dict(saved["critic"])
            scale = torch.nn.Parameter(saved["log_std"].to(device).clone())
            opt = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
            # CPU Adam may reuse the supplied moment tensors by reference.
            # A treatment or retry must never inherit an earlier proposal's updates.
            restore_ppo_optimizer(opt, deepcopy(saved["optimizer"]), net, critic, scale)
            opt.param_groups[0]["lr"] = arm_rate
            torch.manual_seed(minibatch_seed)
            try:
                stats = ppo_update(net, critic, scale, opt, batches[arm])
            except PPOUpdateRejected as exc:
                observations[arm] = dict(rejected=str(exc))
                break
            observations[arm] = dict(steps=stats["optimizer_steps"], kl=stats["post_update_exact_kl"],
                                     rate=stats["learning_rate"], backtracks=len(stats["rejected_ppo_candidates"]))
            if stats["optimizer_steps"] != EPOCHS * MINIBATCHES or stats["rejected_ppo_candidates"]:
                break
            if not 0 <= stats["post_update_exact_kl"] <= TARGET_KL or stats["learning_rate"] != arm_rate:
                raise ValueError("The isolated PPO exceeded its declared rate or KL")
            old = saved["progress"]
            step = old["optimizer_steps"] + stats["optimizer_steps"]
            if any(int(v["step"]) != step for v in opt.state.values()):
                raise ValueError("Isolated Adam update count disagrees with its parent")
            progress = dict(old, status="isolated_reward_experiment", experiment_arm=arm,
                            ppo_updates=old["ppo_updates"] + 1, optimizer_steps=step,
                            rollouts_attempted=old["rollouts_attempted"] + 1,
                            transitions=old["transitions"] + capture["transitions"],
                            checkpoint_sequence=old["checkpoint_sequence"] + 1)
            state = dict(mean_policy=net.state_dict(), critic=critic.state_dict(), log_std=scale.detach(),
                         optimizer=opt.state_dict(), progress=progress, torch_rng=torch.get_rng_state(),
                         official_initialization=provenance["official_initialization"],
                         minibatch_seed=minibatch_seed, device=str(device), parent_sha256=capture["parent_sha256"],
                         batch_sha256=capture["sample_sha256"])
            accepted[arm] = state, stats
        attempts.append(dict(attempt=trial, initial_rate=rate, arms=observations))
        if len(accepted) == 2:
            break
        rate *= PPO_BACKTRACK_FACTOR
    else:
        raise ValueError(f"Could not find a matched full PPO budget: {attempts}")
    children = {}
    for arm, (state, stats) in accepted.items():
        ck = dest / f"{arm}.pt"
        if ck.exists():
            raise FileExistsError(ck)
        atomic_write(ck, lambda stream: torch.save(state, stream))
        children[arm] = dict(path=str(ck), checkpoint_sha256=file_sha256(ck),
                             actor_sha256=actor_digest(state["mean_policy"]), stats=stats)
    if children["control"]["actor_sha256"] == children["treatment"]["actor_sha256"]:
        raise ValueError("The one-change intervention produced identical actor/encoder parameters")
    feature = "actor_gae_lambda" if actor_gae_lambda is not None else "learning_rate"
    total_delta = events["total_reward_delta"] if events is not None else 0.
    event_count = events["nonzero_episodes"] if events is not None else 0
    if all_support_ankle:
        feature = "all-support-ankle-v1"
        total_delta = feature_inputs["total_ankle_delta"]
        event_count = len(feature_inputs["affected_slots"])
    if remove_approach:
        feature = "remove_approach_credit"
        total_delta = -sum(lane["approach_credit"] for lane in credits)
        event_count = sum(lane["approach_credit"] > 0 for lane in credits)
    meta = dict(parent_sha256=capture["parent_sha256"], sample_sha256=capture["sample_sha256"],
                receipt_sha256=capture["receipt_sha256"], **feature_inputs,
                transitions=capture["transitions"], lanes=capture["lanes"], teacher=False,
                minibatch_seed=minibatch_seed, optimizer_device=str(device), shared_accepted_lr=rate if treatment_lr_scale is None else None,
                parent_optimizer_steps=saved["progress"]["optimizer_steps"], matched_steps=EPOCHS * MINIBATCHES,
                feature=events["reward_feature"] if events is not None else feature,
                total_reward_delta=total_delta, nonzero_events=event_count,
                attempts=attempts, children=children)
    replace_json(dest / "paired-training.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--rollout", type=int, default=1)
    features = parser.add_mutually_exclusive_group()
    features.add_argument("--all-support-ankle", action="store_true",
                          help="Apply the unchanged ankle-risk cost to each loaded support foot on all tops")
    features.add_argument("--first-riser-deficit-only", action="store_true")
    features.add_argument("--departure-lip-impulse", action="store_true",
                          help="Apply the calibrated side impulse coefficient to descent departure lip contacts")
    features.add_argument("--treatment-lr-scale", type=float,
                          help="Scale the treatment learning rate while preserving the entire PPO reward and batch")
    features.add_argument("--actor-gae-lambda", type=float,
                          help="Change the treatment policy advantage trace while retaining the original critic targets")
    features.add_argument("--remove-approach", action="store_true",
                          help="Remove approach credit from each action using its archived physics reward components")
    features.add_argument("--first-ordered-landing", action="store_true",
                          help="Add a single half point at the first verified foothold without skipping a tread")
    features.add_argument("--rear-departure-cost", action="store_true",
                          help="Charge one extra hazard cost for a verified rear-foot departure-face strike")
    parser.add_argument("--wait-for-sample", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--landmark-receipt", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if args.fit:
        if (not args.departure_lip_impulse and args.treatment_lr_scale is None and args.actor_gae_lambda is None
                and not args.remove_approach and not args.first_ordered_landing and not args.rear_departure_cost
                and not args.all_support_ankle and not args.landmark_receipt):
            parser.error("--fit requires the native --landmark-receipt")
        result = fit(args.output.resolve(), args.landmark_receipt, torch.device(args.device),
                     first_riser_deficit_only=args.first_riser_deficit_only, departure_lip_impulse=args.departure_lip_impulse,
                     treatment_lr_scale=args.treatment_lr_scale, actor_gae_lambda=args.actor_gae_lambda,
                     remove_approach=args.remove_approach, first_ordered_landing=args.first_ordered_landing,
                     rear_departure_cost=args.rear_departure_cost, all_support_ankle=args.all_support_ankle)
        print(json.dumps({k: v for k, v in result.items() if k != "children"}), flush=True)
        return
    if args.wait_for_sample:
        sample = args.training / "rolling/samples.npz"
        pinned = args.output / f"rollout-{args.rollout:04d}.npz"
        while not pinned.is_file():
            if sample.exists():
                with np.load(sample, allow_pickle=False) as current:
                    if int(current["rollout_index"]) >= args.rollout:
                        break
            time.sleep(1)
    receipt = capture(args.training.resolve(), args.output.resolve(),
                      parent=args.parent.resolve() if args.parent else None, rollout=args.rollout)
    print(json.dumps(receipt, default=str), flush=True)


if __name__ == "__main__":
    main()
