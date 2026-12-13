"""Compare both optimizer schedules using only the first successor native PPO batch and its sealed inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np
import torch

from pin_first_batch import PARENT, PINS, ROOT, TARGET, digest
from check_optimizer import FIELDS, MODE, PREVIOUS_SPLIT_MODE, array_hash, epoch_orders, fit_in_order, load, migrate, parameters, restore, train
from check_collection_rng import verify as verify_sampling
from matched_fit import delta, groups, metrics, outputs
from simulation.isaaclab.stair_command_successor import verify


def step_counters(model):
    optimizer = model[-1]
    return {name: int(optimizer.state[param]["step"]) for name, param in parameters(model).items()}


def grouped_steps(before, after):
    result = {}
    for group in ("actor", "encoder", "critic", "log_std"):
        names = [k for k in before if k.split(".")[0] == group]
        assert names
        result[group] = dict(tensors=len(names), before=dict(Counter(before[n] for n in names)),
                             after=dict(Counter(after[n] for n in names)),
                             deltas=dict(Counter(after[n] - before[n] for n in names)))
    return result


def ppo_metrics(stats):
    keys = ("optimizer_schedule", "proposed_policy_lr", "learning_rate", "next_learning_rate",
            "accepted_log_std_lr", "next_log_std_lr", "rejected_ppo_candidates", "post_update_exact_kl",
            "mean_shift_kl", "mean_only_kl", "scale_only_kl", "max_log_std_change",
            "min_action_std", "max_action_std", "mean_action_std", "critic_lr",
            "pre_update_log_prob_max_abs_error", "max_actor_head_change")
    return {k: stats[k] for k in keys if k in stats}


def run(directory):
    seal = verify(ROOT)
    assert seal["phase"]["parent_sha256"] == PARENT and seal["phase"]["training_mode"] == "random-speed-entry-v5"
    manifest = json.loads((directory/"sources.json").read_bytes())
    sources = {k: manifest[k] for k in ("parent", "child", "samples", "receipt", "raw")}
    assert all(digest(Path(s["pin"])) == s["sha256"] for s in sources.values())
    assert sources["parent"]["sha256"] == PARENT
    native = manifest["native_progress"]
    parent = load(Path(sources["parent"]["pin"]))
    child = load(Path(sources["child"]["pin"]))
    assert native["ppo_updates"] == child["progress"]["ppo_updates"] == TARGET
    assert parent["progress"]["ppo_updates"] == TARGET-1
    info = json.loads(Path(sources["receipt"]["pin"]).read_bytes())
    assert info["run_id"].endswith(f"/rollout-{TARGET:08d}-primary")
    assert all(lane["course_geometry"]["command_protocol"] == "random-speed-entry-v5" for lane in info["lanes"])
    with np.load(sources["samples"]["pin"], allow_pickle=False) as archive:
        assert int(archive["rollout_index"]) == TARGET
        batch = {name: torch.from_numpy(archive[name]) for name in FIELDS}
    ids = np.stack((batch["episode_tick"].numpy(), batch["slot"].numpy()), axis=1).astype("<i8")
    with np.load(sources["raw"]["pin"], allow_pickle=False) as archive:
        permutation = np.lexsort((archive["action_slot"], archive["action_episode_tick"]))
        assert np.array_equal(ids, np.stack((archive["action_episode_tick"][permutation], archive["action_slot"][permutation]), axis=1))
        assert np.array_equal(archive["action_raw_action"][permutation], batch["raw_action"].numpy())
    seed, begin = struct.unpack("<QQ", parent["cuda_rng"].numpy().tobytes())
    child_seed, end = struct.unpack("<QQ", child["cuda_rng"].numpy().tobytes())
    decisions = len(train.collected_decisions(batch))
    start = begin + 4*decisions
    source = dict(physical_receipt=sources["receipt"]["pin"], physical_dataset_sha256=sources["raw"]["sha256"],
                  parent=sources["parent"]["pin"], rng=dict(seed=seed, pre_rollout_offset=begin, post_collection_offset=start))
    (directory/"source.json").write_text(json.dumps(source, indent=2) + "\n")
    sample_proof = verify_sampling(directory)
    orders, ties, predicted_end = epoch_orders(seed, start, len(ids), 5)
    assert seed == child_seed == 31001 and predicted_end == end
    assert native["transitions"] - parent["progress"]["transitions"] == len(ids)
    assert native["optimizer_steps_this_update"] == child["progress"]["optimizer_steps"]-parent["progress"]["optimizer_steps"] == 20
    base, real = restore(parent), restore(child)
    base_stats, real_stats = outputs(base, batch), outputs(real, batch)
    before = step_counters(base)
    after = step_counters(real)
    assert all(after[n] - v == 20 for n, v in before.items())
    result = dict(scope="Paired CPU optimizer updates on the first native v5 rollout. Exact archived 29-axis actions, lane decisions and target returns are shared. CPU and GPU numerical differences are quantified against the saved native v3 child.",
                  run=info["run_id"], source_commit=seal["source_commit"],
                  verified_run_attestation_sha256=digest(ROOT/"successor-attestation.json"),
                  native_update=TARGET, pins=sources, transitions=len(ids), lanes=len(info["lanes"]),
                  terminal_counts=dict(Counter(lane["outcome"] for lane in info["lanes"])),
                  sampling_verification=sample_proof, native_ppo_seed=seed, native_end_shuffle_offset=end,
                  native_minibatch_epoch_hashes=[array_hash(ids[p]) for p in orders], duplicate_sort_key_islands=ties,
                  normalized_advantage_sha256=array_hash((batch["advantage"] - batch["advantage"].mean()) /
                                                         (batch["advantage"].std(unbiased=False)+1e-8)),
                  native=dict(optimizer=ppo_metrics(native), parent_child_weight_changes=groups(base, real),
                              adam_steps=grouped_steps(before, after),
                              on_native_batch=metrics(base_stats, real_stats, batch["returns"])), cpu={})
    for mode in (PREVIOUS_SPLIT_MODE, MODE):
        model = restore(parent)
        if mode == MODE:
            migrate(model)
        full_candidates = []
        def observe_candidate():
            candidate = outputs(model, batch)
            report = metrics(base_stats, candidate, batch["returns"])
            full_candidates.append(dict(gaussian_kl=report["gaussian_kl"],
                                        actor_lr=model[-1].param_groups[0]["lr"],
                                        log_std_lr=model[-1].param_groups[2]["lr"]))
        fit, order_hashes = fit_in_order(model, batch, ids, orders, observe_candidate)
        checked = [p["exact_kl"] for p in fit["rejected_ppo_candidates"] if p["reason"] == "full_rollout_kl"]
        checked.append(fit["post_update_exact_kl"])
        for got, expected in zip(full_candidates, checked, strict=True):
            assert abs(got["gaussian_kl"]["total"] - expected) < 2e-6

        assert order_hashes == result["native_minibatch_epoch_hashes"]
        end_stats = outputs(model, batch)
        counters = step_counters(model)
        assert all(counters[n] - v == 20 for n, v in before.items())
        result["cpu"][mode] = dict(optimizer=ppo_metrics(fit), full_candidate_kl_in_order=full_candidates,
                                    adam_steps=grouped_steps(before, counters),
                                    parent_child_weight_changes=groups(base, model),
                                    on_native_batch=metrics(base_stats, end_stats, batch["returns"]),
                                    cpu_to_native_child_weight_difference=groups(real, model),
                                    cpu_to_native_child_joint_predictions=delta(end_stats[0], real_stats[0]))
        print(mode, fit["post_update_exact_kl"], len(fit["rejected_ppo_candidates"]), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", type=Path, default=PINS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    result = run(args.pins)
    assert not torch.cuda.is_initialized()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
