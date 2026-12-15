# Author: Codex (IIC)
"""Fit a matched control on the first heading-penalized native PPO batch."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer
from simulation.isaaclab.stair_safe_step_train import rollout_gae
from simulation.isaaclab.stair_heading_reward import HEADING_TERMS
from simulation.isaaclab.stair_train import (
    atomic_write, file_digest, make_critic, ppo_update, replace_json,
)
from simulation.isaaclab.stair_verification import actor_digest
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def verified_collection(training, parent_sha, rollout, batch):
    traces = training / "partial-traces"
    index = traces / "all-rollouts/index.jsonl"
    label = f"{training.parent.name}/rollout-{rollout:08d}-primary"
    matches = []
    for line in index.read_text().splitlines():
        row = json.loads(line)
        if (row["run_id"], row["checkpoint_sha256"], row["status"]) == (label, parent_sha, "recorded"):
            matches.append(row)
    if len(matches) != 1:
        raise ValueError("Expected one sealed primary collection for this parent and rollout")
    evidence = matches[0]
    receipt = traces / evidence["receipt_path"]
    record = json.loads(receipt.read_text())
    raw = receipt.parent / record["dataset"]["path"]
    if (record["policy_mode"] != "ppo_sample" or record["checkpoint_sha256"] != parent_sha
            or len(record["lanes"]) != 75 or file_digest(receipt) != evidence["receipt_sha256"]
            or file_digest(raw) != evidence["dataset_sha256"]):
        raise ValueError("Native collection provenance mismatch")
    with np.load(raw, allow_pickle=False) as data:
        # A record can arrive grouped by lane, while the PPO batch is ordered by physics time.
        order = np.lexsort((data["action_slot"], data["action_episode_tick"]))
        for field in ("slot", "episode_tick", "accepted_tick", "raw_action"):
            if not np.array_equal(data["action_" + field][order], batch[field].cpu().numpy()):
                raise ValueError(f"Sealed sample and native physics differ for {field}")
        terms = data["action_reward_terms"][order]
        names = record["reward_names"]
        penalty_columns = [names.index(key) for key in HEADING_TERMS]
        old_reward = sum(terms[:, i] for i in range(len(names)) if i not in penalty_columns)
        reference = batch["reward"]
        torch.testing.assert_close(reference.new_tensor(sum(terms.T)), reference, rtol=0, atol=0)
        torch.testing.assert_close(reference.new_tensor(sum(terms[:, i] for i in penalty_columns)),
                                   batch["heading_penalty"], rtol=0, atol=0)
        costs = {key: float(terms[:, i].sum()) for key, i in zip(HEADING_TERMS, penalty_columns)}
    return reference.new_tensor(old_reward), dict(
        path=str(receipt), sha256=evidence["receipt_sha256"], dataset_sha256=evidence["dataset_sha256"],
        seed=record["seed"], train_outcomes=evidence["outcomes"], signed_reward_components=costs)


def fit(root, training, parent_sha, treatment_sha):
    parent_path = root / "parent.pt"
    native_path = root / "first-treated-child.pt"
    sample_path = root / "first-treated-samples.npz"
    if file_digest(parent_path) != parent_sha or file_digest(native_path) != treatment_sha:
        raise ValueError("Unexpected pinned parent or treatment checkpoint")
    if (root / "control.pt").exists():
        raise FileExistsError(root / "control.pt")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    parent, native = [torch.load(p, map_location="cpu", weights_only=True) for p in (parent_path, native_path)]
    with np.load(sample_path, allow_pickle=False) as saved:
        start_rng = torch.from_numpy(saved["ppo_cuda_rng"])
        rollout = int(saved["rollout_index"])
        batch = {k: torch.from_numpy(saved[k]).to(device) for k in saved.files
                 if k not in ("ppo_cuda_rng", "rollout_index")}
    source, child = parent["progress"], native["progress"]
    size = len(batch["reward"])
    if (source["initialization_mode"] != "author-stair-onnx-finetune-v1"
            or child["ppo_updates"] != source["ppo_updates"] + 1 or rollout != source["rollouts_attempted"] + 1
            or child["transitions"] != source["transitions"] + size or child["rollouts_attempted"] != rollout
            or len(batch["slot"].unique()) != 75):
        raise ValueError("Native update and samples are from different checkpoints")
    old_reward, episode = verified_collection(training, parent_sha, rollout, batch)
    penalty = batch["heading_penalty"]
    if not penalty.isfinite().all() or (penalty > 0).any() or not (penalty < 0).any():
        raise ValueError("Invalid or ineffective native heading penalty")
    # Replay GAE exactly under the original time and terminal masks.
    adv, returns = rollout_gae(batch, batch["reward"], 75, .95)
    torch.testing.assert_close(adv, batch["advantage"], rtol=0, atol=0)
    torch.testing.assert_close(returns, batch["returns"], rtol=0, atol=0)
    result = {}
    for arm in ("treatment", "control"):
        net = StairMeanPolicy().to(device)
        critic = make_critic(device)
        net.load_state_dict(parent["mean_policy"], strict=True)
        critic.load_state_dict(parent["critic"], strict=True)
        scale = torch.nn.Parameter(parent["log_std"].to(device).clone())
        optimizer = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
        restore_ppo_optimizer(optimizer, deepcopy(parent["optimizer"]), net, critic, scale)
        torch.cuda.set_rng_state(start_rng, device)
        data = batch
        if arm == "control":
            adv, returns = rollout_gae(batch, old_reward, 75, .95)
            data = dict(batch, reward=old_reward, advantage=adv, returns=returns)
        stats = ppo_update(net, critic, scale, optimizer, data)
        if stats["optimizer_steps"] != child["optimizer_steps"] - source["optimizer_steps"]:
            raise ValueError(f"Unequal optimizer budget in {arm}")
        if stats["rejected_ppo_candidates"]:
            raise ValueError(f"Unmatched PPO backtracking in {arm}")
        after_rng = torch.cuda.get_rng_state(device)
        if not torch.equal(after_rng, native["cuda_rng"]):
            raise ValueError("Post-update GPU RNG differs from native training")
        actor = net.state_dict()
        if arm == "treatment":
            errors = {}
            for tag, actual, expected in (("actor_encoder", actor, native["mean_policy"]),
                                          ("critic", critic.state_dict(), native["critic"]),
                                          ("log_std", {"v": scale}, {"v": native["log_std"]})):
                errors[tag] = max(float((v.detach().cpu()-expected[k]).abs().max()) for k,v in actual.items())
                for key, value in actual.items():
                    torch.testing.assert_close(value.cpu(), expected[key], atol=1e-6, rtol=0)
            result["native_replay_max_abs_error"] = errors
        else:
            if actor_digest(actor) == actor_digest(native["mean_policy"]):
                raise ValueError("Control and treatment did not diverge")
            progress = dict(source, status="isolated_heading_control", ppo_updates=child["ppo_updates"],
                            rollouts_attempted=rollout, optimizer_steps=child["optimizer_steps"],
                            checkpoint_sequence=child["checkpoint_sequence"], transitions=child["transitions"])
            state = dict(mean_policy=actor, critic=critic.state_dict(), log_std=scale.detach(),
                         optimizer=optimizer.state_dict(), torch_rng=native["torch_rng"], cuda_rng=after_rng,
                         progress=progress, parent_sha256=parent_sha, experiment_arm=arm)
            atomic_write(root / "control.pt", lambda stream: torch.save(state, stream))
        result[arm] = dict(actor_sha256=actor_digest(actor), stats=stats)
    result.update(parent_sha256=parent_sha, treatment_sha256=treatment_sha, control_sha256=file_digest(root/"control.pt"),
                  sample_sha256=file_digest(sample_path), training_receipt=episode, parent_update=source["ppo_updates"],
                  rollout=rollout, transitions=size, lanes=75, samples_penalized=int((penalty<0).sum()),
                  total_heading_cost=float(penalty.double().sum()), per_lane_heading_cost=[
                      float(penalty[batch["slot"]==i].double().sum()) for i in range(75)],
                  pre_optimizer_cuda_rng_sha256=sha256(start_rng.numpy().tobytes()).hexdigest())
    replace_json(root / "paired-ppo.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--treatment-sha256", required=True)
    args = parser.parse_args()
    fit(args.study, args.training, args.parent_sha256, args.treatment_sha256)
