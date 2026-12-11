# Author: Codex (IIC)
"""Pin the first official PPO rollout and fit a matched, teacher-free reward A/B."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, command_protocol
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_official import MODE
from simulation.isaaclab.stair_safe_step_train import analyze_archive, assign_rewards
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_train import (
    EPOCHS, GAIT_RULE_ID, MINIBATCHES, PPO_BACKTRACK_FACTOR, PPOUpdateRejected, TARGET_KL,
    atomic_write, make_critic, ppo_update, replace_json, sync_directory,
)
from simulation.isaaclab.stair_verification import actor_digest
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def capture(training, dest):
    dest.mkdir(parents=True, exist_ok=True)
    ck = training / "checkpoint-0000.pt"
    sample = dest / "rollout-0001.npz"
    if not sample.exists():
        # Atomic rolling updates may advance between lookup and inspection. Verify
        # the pinned inode before giving it the permanent first-rollout name.
        with TemporaryDirectory(dir=dest) as tmp:
            candidate = Path(tmp) / sample.name
            os.link(training / "rolling/samples.npz", candidate)
            with np.load(candidate, allow_pickle=False) as data:
                if int(data["rollout_index"]) != 1:
                    raise ValueError("First official rollout has already left the rolling slot")
            try:
                os.link(candidate, sample)
                sync_directory(dest)
            except FileExistsError:
                pass
    with np.load(sample, allow_pickle=False) as data:
        if int(data["rollout_index"]) != 1:
            raise ValueError("First official rollout was not captured")
        batch = {key: data[key] for key in ("slot", "episode_tick", "accepted_tick", "raw_action", "body_history", "depth_history")}
    manifest = json.loads((training / "manifest.json").read_text())
    seed = manifest["seed"]
    parent_sha = file_sha256(ck)
    matches = []
    for p in (training / "partial-traces/all-rollouts").glob("*/receipt.json"):
        raw = json.loads(p.read_text())
        if raw["run_id"] == f"{training.parent.name}/rollout-00000001-primary" and raw["checkpoint_sha256"] == parent_sha:
            matches.append((p, raw))
    if len(matches) != 1:
        raise ValueError("Need one sealed official first rollout from the exact bootstrap checkpoint")
    receipt, raw = matches[0]
    physics = receipt.with_name(raw["dataset"]["path"])
    if (raw["policy_mode"] != "ppo_sample" or raw["status"] != "recorded" or len(raw["lanes"]) != 75
            or raw["seed"] != seed or raw["gait_rule_id"] != SAFE_GAIT_RULE_ID or not all(
                lane["course_geometry"]["command_protocol"] == OPERATOR_CLOCK_PROTOCOL for lane in raw["lanes"])
            or file_sha256(receipt) != receipt.parent.name or file_sha256(physics) != raw["dataset"]["sha256"]):
        raise ValueError("Invalid official first-rollout evidence")
    with np.load(physics, allow_pickle=False) as archive:
        lookup = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(archive["action_slot"], archive["action_episode_tick"]))}
        indices = [lookup[(s, t)] for s, t in zip(batch["slot"], batch["episode_tick"])]
        for key in ("raw_action", "body_history", "accepted_tick"):
            if not np.array_equal(batch[key], archive["action_" + key][indices]):
                raise ValueError(f"Saved PPO {key} does not match recorded inference")
        hashes = archive["action_depth_history_sha256"][indices]
        if any(sha256(img.tobytes()).digest() != digest.tobytes() for img, digest in zip(batch["depth_history"], hashes)):
            raise ValueError("PPO depth does not match actual inference")
    p = torch.load(ck, map_location="cpu", weights_only=True)
    if p["progress"].get("initialization_mode") != MODE or p["progress"]["optimizer_steps"] or p["optimizer"]["state"]:
        raise ValueError("A/B must start from fresh official checkpoint zero")
    result = dict(parent_path=str(ck), parent_sha256=parent_sha, sample_path=str(sample), sample_sha256=file_sha256(sample),
                  receipt_path=str(receipt), receipt_sha256=file_sha256(receipt), dataset_sha256=file_sha256(physics),
                  rollout=1, transitions=len(indices), lanes=len(raw["lanes"]), physics_seed=seed,
                  behavior_policy_sha256=raw["behavior_policy_sha256"], reset_deltas=raw["reset_metadata"]["reset_deltas"],
                  verified_columns=["slot", "episode_tick", "accepted_tick", "raw_action", "body_history", "depth_history"],
                  outcomes=dict(Counter(l["outcome"] for l in raw["lanes"])))
    replace_json(dest / "capture.json", result)
    return result


def fit(dest, landmark_receipt, device, minibatch_seed=73001):
    """Fit both arms from scratch for each shared LR trial, without touching the writer."""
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
    reference = json.loads(landmark_receipt.read_text())
    if reference["checkpoint_sha256"] != capture["parent_sha256"]:
        raise ValueError("Use physically measured sole landmarks from the same official checkpoint")
    landmarks = reference["toe_landmarks_foot_local_m"]
    primary = analyze_archive(archive, landmarks)
    replace_json(dest / "first-step-opportunities.json", primary)
    ascent_positives = sum(e["reward_delta"] > 0 and e["course"] != "down" for e in primary["lanes"])
    events = primary if ascent_positives else analyze_archive(archive, landmarks, deficit=True)
    replace_json(dest / "selected-reward-events.json", events)
    if not events["nonzero_episodes"]:
        raise ValueError("Neither preregistered training opportunity had identifying signal")
    with np.load(sample, allow_pickle=False) as npz:
        common = {k: torch.from_numpy(npz[k]).to(device) for k in npz.files if k != "rollout_index"}
    batches = {name: assign_rewards(common, events["lanes"], name == "treatment") for name in ("control", "treatment")}
    saved = torch.load(parent, weights_only=True, map_location="cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3 if device.type == "cpu" else 1)
    rate = saved["optimizer"]["param_groups"][0]["lr"]
    attempts = []
    for trial in range(7):
        accepted = {}
        observations = {}
        for arm in ("control", "treatment"):
            net = StairMeanPolicy().to(device)
            critic = make_critic(device)
            net.load_state_dict(saved["mean_policy"])
            critic.load_state_dict(saved["critic"])
            scale = torch.nn.Parameter(saved["log_std"].to(device).clone())
            opt = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
            opt.load_state_dict(saved["optimizer"])
            opt.param_groups[0]["lr"] = rate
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
            if not 0 <= stats["post_update_exact_kl"] <= TARGET_KL or stats["learning_rate"] != rate:
                raise ValueError("The isolated PPO exceeded its declared rate or KL")
            progress = dict(saved["progress"], status="isolated_reward_experiment", experiment_arm=arm,
                            ppo_updates=1, optimizer_steps=stats["optimizer_steps"], rollouts_attempted=1,
                            transitions=capture["transitions"], checkpoint_sequence=1)
            state = dict(mean_policy=net.state_dict(), critic=critic.state_dict(), log_std=scale.detach(),
                         optimizer=opt.state_dict(), progress=progress, torch_rng=torch.get_rng_state(),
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
    meta = dict(parent_sha256=capture["parent_sha256"], sample_sha256=capture["sample_sha256"],
                receipt_sha256=capture["receipt_sha256"], landmark_receipt=str(landmark_receipt),
                landmark_receipt_sha256=file_sha256(landmark_receipt), toe_local_m=landmarks,
                transitions=capture["transitions"], lanes=capture["lanes"], teacher=False,
                minibatch_seed=minibatch_seed, optimizer_device=str(device), shared_accepted_lr=rate,
                matched_steps=EPOCHS * MINIBATCHES, ascent_positive_opportunities=ascent_positives,
                feature=events["reward_feature"], total_reward_delta=events["total_reward_delta"],
                nonzero_events=events["nonzero_episodes"], attempts=attempts, children=children)
    replace_json(dest / "paired-training.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-for-sample", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--landmark-receipt", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if args.fit:
        if not args.landmark_receipt:
            parser.error("--fit requires the native --landmark-receipt")
        result = fit(args.output.resolve(), args.landmark_receipt, torch.device(args.device))
        print(json.dumps({k: v for k, v in result.items() if k != "children"}), flush=True)
        return
    if args.wait_for_sample:
        while not (args.training / "rolling/samples.npz").exists():
            time.sleep(1)
    print(json.dumps(capture(args.training.resolve(), args.output.resolve()), default=str), flush=True)


if __name__ == "__main__":
    main()
