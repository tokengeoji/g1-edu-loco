"""CPU-only material PPO318 migration and paired v2/v3 fits on sealed native PPO315 and 317 data."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE.parent / "2026-12-13-isaac-optimizer-migration" / "matched-material-315"))
from matched_fit import CHILD, DIGEST, DIR, FILE, PARENT, RECEIPT, ROOT, array_hash, file_hash, parameters, restore
from replay_order import epoch_orders
from simulation.isaaclab import stair_train as train
from simulation.isaaclab.stair_ppo_optimizer import MODE, PREVIOUS_SPLIT_MODE, split_official_optimizer

CHECKPOINT_318 = "c3fabb84693f43c9dfef2ed8afba4e9f9b74f64569e4a2618583bbeefc3e3e32"
ARCHIVE_317 = Path("/workspace/runs/g1-material-backtrack-causes/native317")
FIELDS = ("body_history", "depth_history", "critic_input", "raw_action", "old_log_prob", "value",
          "advantage", "returns", "slot", "episode_tick", "terminal")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def migrate(model):
    net, critic, scale, optimizer = model
    group = optimizer.param_groups[0]
    assert group["schedule"] == PREVIOUS_SPLIT_MODE
    split_official_optimizer(optimizer, net, critic, scale, fresh=False)
    assert group["schedule"] == MODE


def state_fingerprint(model, moments):
    digest = sha256()
    count = 0
    for name, parameter in parameters(model).items():
        tensors = model[-1].state[parameter].items() if moments else [("weight", parameter)]
        for field, value in sorted(tensors):
            digest.update(f"{name}/{field}/{tuple(value.shape)}/{value.dtype}".encode())
            digest.update(value.detach().numpy().tobytes())
            count += 1
    return dict(tensors=count, sha256=digest.hexdigest())


def check_parent():
    path = DIR / "checkpoint-318.pt"
    pin = path.with_suffix(".json")
    saved = load(path)
    remote = ROOT / "drive-verified" / f"318-{CHECKPOINT_318}.json"
    receipt = json.loads(remote.read_bytes())
    assert file_hash(path) == json.loads(pin.read_bytes())["sha256"] == receipt["remote_sha256"] == CHECKPOINT_318
    assert path.stat().st_size == receipt["remote_bytes"] == receipt["bytes"] and receipt["shared"] is False
    model = restore(saved)
    lr = lambda: [g["lr"] for g in model[-1].param_groups]
    weights = state_fingerprint(model, False)
    moments = state_fingerprint(model, True)
    before = lr()
    remaining = model[-1].param_groups[0]["warmup_remaining"]
    migrate(model)
    assert weights == state_fingerprint(model, False) and moments == state_fingerprint(model, True)
    assert model[-1].param_groups[0]["warmup_remaining"] == remaining
    assert lr()[:2] == before[:2] and lr()[2] <= .0003
    # Reconstruct independent nn.Parameters and optimizer from serialized v3 state.
    snapshot = dict(saved, optimizer=deepcopy(model[-1].state_dict()))
    reloaded = restore(snapshot)
    assert moments == state_fingerprint(reloaded, True) and weights == state_fingerprint(reloaded, False)
    assert reloaded[-1].state_dict()["param_groups"] == snapshot["optimizer"]["param_groups"]
    return dict(checkpoint=str(path), sha256=CHECKPOINT_318, bytes=path.stat().st_size,
                local_receipt=str(pin), receipt_sha256=file_hash(pin),
                prior_verified_drive_receipt=str(remote), prior_verified_drive_receipt_sha256=file_hash(remote),
                prior_verified_drive_utc=receipt["sha256_verified_utc"],
                update=saved["progress"]["ppo_updates"], role_order=[g["role"] for g in model[-1].param_groups],
                v2_rates=before, v3_rates=lr(), warmup_remaining_before_and_after=remaining,
                weights_before_after_and_reload=weights, adam_before_after_and_reload=moments)


def fit_in_order(model, batch, ids, orders, on_full_candidate=None):
    attempts = []
    native_fit = train.fit_ppo

    def fit_with_native_order(*args):
        sequence = []
        attempts.append(sequence)
        def draw(n, device):
            assert device.type == "cpu" and n == len(ids)
            p = orders[len(sequence)]
            sequence.append(array_hash(ids[p]))
            return torch.from_numpy(p)
        with patch.object(torch, "randperm", draw):
            fitted = native_fit(*args)
        if on_full_candidate is not None:
            on_full_candidate()
        return fitted

    with patch.object(train, "fit_ppo", fit_with_native_order):
        stats = train.ppo_update(*model, batch)
    order_hashes = [array_hash(ids[p]) for p in orders]
    assert all(a == order_hashes[:len(a)] for a in attempts) and attempts[-1] == order_hashes
    assert stats["optimizer_steps"] == 20 and stats["post_update_exact_kl"] <= train.TARGET_KL
    return stats, order_hashes


def compare(index, files, expected):
    parent_path, child_path, sample_path = files
    parent_hash, child_hash, sample_hash, receipt_hash = expected
    assert [file_hash(p) for p in files] == expected[:3]
    parent, child = load(parent_path), load(child_path)
    receipt = ROOT / "training/partial-traces/all-rollouts" / receipt_hash / "receipt.json"
    evidence = json.loads(receipt.read_bytes())
    raw = receipt.parent / evidence["dataset"]["path"]
    assert file_hash(receipt) == receipt_hash and file_hash(raw) == evidence["dataset"]["sha256"]
    assert evidence["checkpoint_sha256"] == parent_hash and len(evidence["lanes"]) == 75
    assert parent["progress"]["ppo_updates"] == index-1 and child["progress"]["ppo_updates"] == index
    with np.load(sample_path, allow_pickle=False) as archive:
        assert int(archive["rollout_index"]) == index
        batch = {key: torch.from_numpy(archive[key]) for key in FIELDS}
    ids = np.stack((batch["episode_tick"].numpy(), batch["slot"].numpy()), axis=1).astype("<i8")
    with np.load(raw, allow_pickle=False) as archive:
        order = np.lexsort((archive["action_slot"], archive["action_episode_tick"]))
        assert np.array_equal(ids, np.stack((archive["action_episode_tick"][order], archive["action_slot"][order]), axis=1))
        assert np.array_equal(batch["raw_action"].numpy(), archive["action_raw_action"][order])
    seed, begin = struct.unpack("<QQ", parent["cuda_rng"].numpy().tobytes())
    child_seed, end = struct.unpack("<QQ", child["cuda_rng"].numpy().tobytes())
    decisions = len(train.collected_decisions(batch))
    orders, ties, replay_end = epoch_orders(seed, begin + 4*decisions, len(ids), 5)
    assert seed == child_seed == 31001 and replay_end == end
    results = {}
    for mode in (PREVIOUS_SPLIT_MODE, MODE):
        model = restore(parent)
        if mode == MODE:
            migrate(model)
        stats, order_hashes = fit_in_order(model, batch, ids, orders)
        results[mode] = {key: stats[key] for key in (
            "optimizer_steps", "pre_update_log_prob_max_abs_error", "proposed_policy_lr", "learning_rate",
            "next_learning_rate", "accepted_log_std_lr", "next_log_std_lr", "post_update_exact_kl",
            "rejected_ppo_candidates", "mean_action_std", "min_action_std", "max_action_std", "max_actor_head_change")}
        if mode == MODE:
            results[mode].update({k: stats[k] for k in ("mean_shift_kl", "scale_only_kl", "mean_only_kl", "max_log_std_change")})
        print(index, mode, stats["post_update_exact_kl"], len(stats["rejected_ppo_candidates"]), flush=True)
    published = child["progress"]["optimizer_last_update"]
    return dict(parent=str(parent_path), child=str(child_path), samples=str(sample_path), receipt=str(receipt),
                parent_sha256=parent_hash, native_child_sha256=child_hash, samples_sha256=sample_hash,
                receipt_sha256=receipt_hash, raw_sha256=evidence["dataset"]["sha256"],
                transitions=len(ids), started_lanes=len(evidence["lanes"]), seed=seed,
                native_epoch_transition_hashes=order_hashes, duplicate_sort_key_islands=ties,
                native_v2_exact_kl=published["post_update_exact_kl"],
                native_v2_discarded_candidates=len(published["rejected_ppo_candidates"]),
                cpu=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    result = dict(scope="CPU optimizer replay, one accepted PPO update per arm and dataset. Native inputs and minibatch order matched. Gait outcomes require native frozen-policy physics.",
                  parent_318=check_parent(), samples={})
    print("Verified material318 Adam and model identity across both migration and reload", flush=True)
    sources = [(315, [DIR/"child-sequence-314.pt", DIR/"child-sequence-315.pt", DIR/FILE],
                [PARENT, CHILD, DIGEST, RECEIPT]),
               (317, [ARCHIVE_317/"checkpoint-0.pt", ARCHIVE_317/"checkpoint-1.pt", ARCHIVE_317/"samples.npz"],
                ["f184c4000be5a0425f712c0b033e9bac34a2a0bdfa69b8989b25b05cf2da1820",
                 "3d8137ed622c282763f9aca61e341a0e2c51a620fb218bd36f4f58069c329c60",
                 "1af5eed48e6930d52676e14c51b4cf778bc9fb6ea18a3c25cfd812b94f1a929f",
                 "bf0d0acedff4fdb95c6519ae4d70caed0ac11d144273e69405238300a27ec7e4"])]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for update, files, expected in sources:
        result["samples"][update] = compare(update, files, expected)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    assert not torch.cuda.is_initialized()
