# Author: Codex (IIC)
"""Compare transition-uniform and episode-uniform policy losses on the sealed PPO310 batch, on CPU."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import kl_divergence


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def new_model(ck):
    net = train.StairMeanPolicy()
    net.load_state_dict(ck["mean_policy"])
    critic = train.make_critic("cpu")
    critic.load_state_dict(ck["critic"])
    scale = nn.Parameter(ck["log_std"].clone())
    opt = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
    opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
    return net, critic, scale, opt


def predictions(net, scale, batch):
    with torch.no_grad():
        pieces = torch.arange(len(batch["raw_action"])).split(256)
        return [train.distribution(net, scale, batch, piece) for piece in pieces]


def compare(p, q):
    with torch.no_grad():
        kls = torch.cat([kl_divergence(x, y) for x, y in zip(p, q)])
        delta = torch.cat([x.mean - y.mean for x, y in zip(p, q)])
        return dict(mean_gaussian_kl=kls.mean().item(), rms_raw_joint_mean_change=delta.square().mean().sqrt().item(),
                    max_abs_raw_joint_mean_change=delta.abs().max().item())


def actor_episode_weights(slot):
    """Set the aggregate actor-loss weight of each complete rollout lane to N/number of lanes."""
    counts = torch.bincount(slot.long())
    if not len(counts) or not (counts > 0).all():
        raise ValueError("Expected contiguous, nonempty episode lanes")
    return len(slot) / (len(counts) * counts[slot.long()].float())


def save_fit(path, arm, net, critic, scale, optimizer, native, parent, steps, sources):
    progress = copy.deepcopy(native["progress"])
    progress.update(optimizer_steps=parent["progress"]["optimizer_steps"] + steps,
                    isolated_cpu_replay={"experiment": "sealed-310-episode-weighting", "arm": arm,
                                         "parent_sha256": sources["parent-309.pt"],
                                         "rollout_sha256": sources["rollout-310.npz"],
                                         "cpu_minibatch_seed": 310, "use": "frozen-evaluation",
                                         "cuda_rng_source": "native historical PPO310 child, no CUDA consumed by CPU fit"})
    ck = dict(mean_policy=net.state_dict(), critic=critic.state_dict(), log_std=scale.detach(),
              optimizer=optimizer.state_dict(), progress=progress, torch_rng=torch.get_rng_state(),
              cuda_rng=native["cuda_rng"].clone())
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as stream:
        torch.save(ck, stream)
    restored = torch.load(tmp, map_location="cpu", weights_only=False)
    new_model(restored)
    for name in ["mean_policy", "critic"]:
        assert all(torch.equal(value, restored[name][key]) for key, value in ck[name].items())
    assert torch.equal(ck["log_std"], restored["log_std"])
    for key, state in ck["optimizer"]["state"].items():
        assert all(torch.equal(v, restored["optimizer"]["state"][key][subkey]) for subkey, v in state.items())
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)
    return dict(file=path.name, sha256=digest(path), size_bytes=path.stat().st_size,
                verified_restore=True, optimizer_parameter_states=len(optimizer.state))


def main(folder):
    expected = {
        "parent-309.pt": "0e927bebf561b39c4be9d4a8149b498f7c4a33af6aa707b7c6dbcff765c8aeb0",
        "child-310.pt": "c91a49f12794b3df4305e25a29b53dc2f9428faefd825f53c85ba6a5cacaecdb",
        "rollout-310.npz": "63099a15b2399c6718ae1f062ebb7e81b2af876ad3b36e430aa4336a23d588e2",
        "slots-310.json": "52cee5cd4a87204cc52cb6c0417067a614079f578625f244739a60027eba243e",
    }
    for name, sha in expected.items():
        assert digest(folder / name) == sha, name
    native = torch.load(folder / "child-310.pt", map_location="cpu", weights_only=False)
    parent = torch.load(folder / "parent-309.pt", map_location="cpu", weights_only=False)
    with np.load(folder / "rollout-310.npz") as pool:
        fields = ("body_history", "depth_history", "critic_input", "raw_action", "old_log_prob", "value", "returns", "slot", "advantage")
        batch = {k: torch.from_numpy(pool[k]) for k in fields}
    slots = json.loads((folder / "slots-310.json").read_text())["slots"]
    n = len(batch["slot"])
    count = torch.bincount(batch["slot"].long())
    assert len(count) == len(slots) == 75 and all(count[x["slot"]] == x["policy_steps"] for x in slots)
    by_outcome = {}
    for slot in slots:
        label = slot["outcome"]
        row = by_outcome.setdefault(label, {"episodes": 0, "transitions": 0})
        row["episodes"] += 1
        row["transitions"] += slot["policy_steps"]
    for row in by_outcome.values():
        row.update(episode_fraction=row["episodes"] / len(slots), transition_fraction=row["transitions"] / n)
    net, _, scale, _ = new_model(parent)
    orig = predictions(net, scale, batch)
    with torch.no_grad():
        behavior = torch.cat([dist.log_prob(actions) for dist, actions in zip(orig, batch["raw_action"].split(256))])
        archive_logp_error = (behavior - batch["old_log_prob"]).abs().max().item()
    # Both arms use the sealed on-policy log probabilities, including the same measured CPU replay discrepancy.
    index = torch.arange(n)
    adv = batch["advantage"]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    w = actor_episode_weights(batch["slot"])
    assert abs(w.mean().item() - 1) < 1e-6
    fits = {}
    outputs = {}
    for label, weights in [("uniform_transition", torch.ones_like(w)), ("equal_episode_actor", w)]:
        net, critic, scale, opt = new_model(parent)
        torch.manual_seed(310)
        result = train.fit_ppo(net, critic, scale, opt, batch, index, adv * weights)
        out = predictions(net, scale, batch)
        outputs[label] = out
        change = compare(orig, out)
        assert change["mean_gaussian_kl"] <= train.TARGET_KL
        receipt = save_fit(folder / f"{label}-310.pt", label, net, critic, scale, opt, native, parent, result["optimizer_steps"], expected)
        fits[label] = dict(result, lr=opt.param_groups[0]["lr"], versus_parent=change, checkpoint=receipt)
    native_model, _, native_scale, _ = new_model(native)
    out_native = predictions(native_model, native_scale, batch)
    record = dict(
        schema="g1-cpu-ppo310-actor-weighting-v1", source_files=expected, fit_source_sha256=digest(Path(train.__file__)),
        native_child_comparison="Historical CUDA minibatch order differs from the shared CPU seed. Both offline arms retain recorded old log probabilities.",
        sample_weight_clipping=False, normalization="one global population z-score of original advantage for both arms, before applying weights; weights average one over batch. No later normalization.",
        experiment="Per-transition weight 1 or N/(75*lane_length) applied to normalized advantages only. Native critic, entropy, shared gradient clipping, optimizer moments and schedule held fixed.",
        outcome_scope="Training collection outcomes are used only to describe batch composition. This is a fixed-batch candidate comparison; no closed-loop results were inferred.",
        torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(), cpu_minibatch_seed=310, n_rows=n,
        min_episode_transitions=int(count.min()), max_episode_transitions=int(count.max()), top10_episode_transitions=int(count.topk(10).values.sum()),
        max_cpu_replay_logprob_abs_error=archive_logp_error, min_equal_episode_row_weight=w.min().item(), max_equal_episode_row_weight=w.max().item(),
        row_ess_equal_episode=float(w.sum().square()/w.square().sum()), by_outcome=by_outcome, fits=fits,
        native_cuda_child_vs_parent=compare(orig, out_native), cpu_control_vs_native_cuda_child=compare(outputs["uniform_transition"], out_native),
        treatment_vs_control=compare(outputs["uniform_transition"], outputs["equal_episode_actor"]),
    )
    target = folder / "actor-weighting-result.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    temp.replace(target)
    print(json.dumps({label: fits[label]["versus_parent"] for label in fits}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    sys.path.insert(0, str(args.source))
    from simulation.isaaclab import stair_train as train
    torch.set_num_threads(2)
    main(args.folder)
