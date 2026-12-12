"""Compare the two optimizer contracts on an archived, sealed native PPO rollout."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import torch

from simulation.isaaclab.stair_ppo_optimizer import split_official_optimizer
from simulation.isaaclab.stair_train import atomic_write, collected_decisions, file_digest, make_critic, ppo_update, replace_json
from simulation.isaaclab.stair_verification import actor_digest
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def compare(root, training, *, factorial=False):
    source = json.loads((root / "source.json").read_text())
    update = source["ppo_updates"]
    parent = root / f"parent-{update-1}.pt"
    native = root / f"original-{update}.pt"
    samples = root / f"samples-{update}.npz"
    archive = source["episode_archive"]
    receipt = training / "partial-traces" / archive["receipt_path"]
    info = json.loads(receipt.read_text())
    raw = receipt.parent / info["dataset"]["path"]
    if any(file_digest(path) != archive[key] for path, key in (
            (parent, "checkpoint_sha256"), (receipt, "receipt_sha256"), (raw, "dataset_sha256"))):
        raise ValueError("Input identity or raw rollout changed")
    origin = torch.load(parent, map_location="cpu", weights_only=True)
    child = torch.load(native, map_location="cpu", weights_only=True)
    with np.load(samples, allow_pickle=False) as data:
        if int(data["rollout_index"]) != update:
            raise ValueError("Unexpected sample archive index")
        batch = {key: torch.from_numpy(data[key]).cuda() for key in data.files if key != "rollout_index"}
    # Recreate every original 29D Gaussian draw; the final CUDA state is the
    # exact minibatch RNG at the collection/optimization boundary.
    with np.load(raw, allow_pickle=False) as data:
        order = np.lexsort((data["action_slot"], data["action_episode_tick"]))
        means = torch.from_numpy(data["action_behavior_mean"][order]).cuda()
        np.testing.assert_array_equal(batch["raw_action"].cpu().numpy(), data["action_raw_action"][order])
    generator = torch.Generator(device="cuda").set_state(origin["cuda_rng"])
    sigma = origin["log_std"].cuda().exp()
    for part in collected_decisions(batch):
        mu = means[part]
        sampled = torch.normal(mu, sigma.expand_as(mu), generator=generator)
        torch.testing.assert_close(sampled, batch["raw_action"][part], rtol=0, atol=0)
    rng = generator.get_state()
    result = dict(parent=str(parent), parent_sha256=file_digest(parent), parent_update=update-1,
                  samples=str(samples), sample_sha256=file_digest(samples), receipt=str(receipt),
                  receipt_sha256=file_digest(receipt), raw=str(raw), raw_sha256=file_digest(raw), seed=info["seed"],
                  episodes=len(info["lanes"]), training_outcomes=dict(Counter(l["outcome"] for l in info["lanes"])),
                  transitions=len(means), rollout_actions_bit_exact=True)
    if (result["episodes"] != 75 or origin["progress"]["ppo_updates"] != update-1
            or child["progress"]["ppo_updates"] != update or actor_digest(dict(origin["mean_policy"], raw_action_log_std=origin["log_std"])) != archive["behavior_policy_sha256"]):
        raise ValueError("Parent identity or lane count mismatch")
    arms = ("groups_only", "critic_rate_only", "policy_rate_only") if factorial else ("control", "adaptive")
    parent_rate = float(origin["optimizer"]["param_groups"][0]["lr"])
    for mode in arms:
        net, critic = StairMeanPolicy().cuda(), make_critic("cuda")
        net.load_state_dict(origin["mean_policy"])
        critic.load_state_dict(origin["critic"])
        scale = torch.nn.Parameter(origin["log_std"].cuda().clone())
        optim = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
        optim.load_state_dict(deepcopy(origin["optimizer"]))
        if mode != "control":
            split_official_optimizer(optim, net, critic, scale, fresh=False)
            if mode in ("groups_only", "critic_rate_only"):
                optim.param_groups[0]["lr"] = parent_rate
            if mode in ("groups_only", "policy_rate_only"):
                optim.param_groups[1]["lr"] = parent_rate
        torch.cuda.set_rng_state(rng)
        stats = ppo_update(net, critic, scale, optim, batch)
        with torch.no_grad():
            estimate = critic(batch["critic_input"]).flatten()
            mse = torch.square(estimate - batch["returns"]).mean().item()
        if factorial:
            result[mode] = dict(actor_sha256=actor_digest(net.state_dict()), trained_batch_value_mse=mse, stats=stats)
            continue
        if mode == "control":
            errors = {key:max((value.cpu()-reference[k]).abs().max().item() for k,value in weights.items())
                      for key, weights, reference in (("policy",net.state_dict(),child["mean_policy"]),
                          ("critic",critic.state_dict(),child["critic"]),("log_std",{"s":scale},{"s":child["log_std"]}))}
            if max(errors.values()) > 1e-6 or not torch.equal(torch.cuda.get_rng_state(), child["cuda_rng"]):
                raise ValueError(f"Control differs from original accepted PPO update: {errors}")
            result["native_replay_max_abs_error"] = errors
            path = native
        else:
            path = root / f"adaptive-{update}.pt"
            progress = dict(child["progress"], optimizer_steps=origin["progress"]["optimizer_steps"] + stats["optimizer_steps"],
                            status="isolated_optimizer_comparison")
            payload = dict(mean_policy=net.state_dict(), critic=critic.state_dict(), log_std=scale.detach(),
                           optimizer=optim.state_dict(), progress=progress, torch_rng=child["torch_rng"],
                           cuda_rng=torch.cuda.get_rng_state(), parent_sha256=result["parent_sha256"])
            atomic_write(path, lambda stream: torch.save(payload, stream))
        result[mode] = dict(checkpoint=str(path), checkpoint_sha256=file_digest(path), actor_sha256=actor_digest(net.state_dict()),
                            trained_batch_value_mse=mse, stats=stats)
    output = "single-factor-optimizer.json" if factorial else "matched-optimizer.json"
    replace_json(root/output, result)


def validate_critic(root, training):
    arms = json.loads((root / "matched-optimizer.json").read_text())
    update = arms["parent_update"] + 2
    src = json.loads((root / f"source-{update}.json").read_text())["episode_archive"]
    sample = root / f"samples-{update}.npz"
    receipt = training / "partial-traces" / src["receipt_path"]
    rec = json.loads(receipt.read_text())
    raw = receipt.parent / rec["dataset"]["path"]
    if (file_digest(receipt) != src["receipt_sha256"] or file_digest(raw) != src["dataset_sha256"]
            or src["checkpoint_sha256"] != arms["control"]["checkpoint_sha256"]):
        raise ValueError("Held-out rollout provenance mismatch")
    with np.load(sample, allow_pickle=False) as archive:
        if int(archive["rollout_index"]) != update:
            raise ValueError("Held-out rollout number mismatch")
        x = torch.from_numpy(archive["critic_input"])
        slot, tick, reward = (archive[k] for k in ("slot", "episode_tick", "reward"))
        gae_target = archive["returns"]
    target = np.zeros(len(reward), dtype=np.float64)
    for lane in rec["lanes"]:
        mask = slot == lane["slot"]
        if not np.array_equal(tick[mask], np.arange(lane["policy_steps"]) * 10):
            raise ValueError("Held-out value labels cross lane boundaries")
        target[mask] = np.cumsum(reward[mask][::-1], dtype=np.float64)[::-1]
    out = dict(rollout=update, episodes=len(rec["lanes"]), transitions=len(x), collection_policy="control",
               sample_sha256=file_digest(sample), physical_receipt_sha256=file_digest(receipt),
               physical_dataset_sha256=file_digest(raw))
    for key in ("control", "adaptive"):
        path = Path(arms[key]["checkpoint"])
        if file_digest(path) != arms[key]["checkpoint_sha256"]:
            raise ValueError("Held-out evaluation checkpoint differs")
        value = make_critic("cpu")
        value.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["critic"])
        with torch.no_grad():
            pred = value(x).flatten().numpy().astype(np.float64)
        out[key] = {}
        for name, y in (("undiscounted_return", target), ("recorded_gae_return", gae_target)):
            out[key][name] = dict(mse=float(np.mean((pred-y)**2)), explained_variance=float(1-np.var(y-pred)/np.var(y)))
    replace_json(root/"heldout-critic.json", out)


def audit_bootstrap(root, capture):
    fixture = json.loads(capture.read_text())
    for key in ("parent", "receipt", "sample"):
        if file_digest(Path(fixture[key+"_path"])) != fixture[key+"_sha256"]:
            raise ValueError(f"Unsealed first-rollout {key}")
    state = torch.load(fixture["parent_path"], map_location="cpu", weights_only=True)
    if state["optimizer"]["state"] or state["progress"]["ppo_updates"]:
        raise ValueError("Expected untouched official bootstrap")
    with np.load(fixture["sample_path"], allow_pickle=False) as raw:
        batch = {k:torch.from_numpy(raw[k]).cuda() for k in raw.files if k != "rollout_index"}
    net, critic = StairMeanPolicy().cuda(), make_critic("cuda")
    net.load_state_dict(state["mean_policy"])
    critic.load_state_dict(state["critic"])
    scale = torch.nn.Parameter(state["log_std"].cuda().clone())
    opt = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
    opt.load_state_dict(deepcopy(state["optimizer"]))
    split_official_optimizer(opt, net, critic, scale, fresh=True)
    generator = torch.Generator(device="cuda").set_state(state["cuda_rng"])
    for part in collected_decisions(batch):
        raw = batch["raw_action"][part]
        torch.normal(torch.zeros_like(raw), torch.ones_like(raw), generator=generator)
    torch.cuda.set_rng_state(generator.get_state())
    before = actor_digest(net.state_dict())
    stats = ppo_update(net, critic, scale, opt, batch)
    after = actor_digest(net.state_dict())
    if (before != after or not torch.equal(scale.cpu(), state["log_std"]) or scale in opt.state
            or any(p in opt.state for p in net.parameters()) or len(opt.state) != len(list(critic.parameters()))
            or stats["post_update_exact_kl"] != 0 or not stats["critic_only"]):
        raise ValueError("First warm-up step changed the Gaussian actor")
    delta = max((v.cpu() - state["critic"][k]).abs().max().item() for k,v in critic.state_dict().items())
    if delta <= 0:
        raise ValueError("Warm-up did not fit the random critic")
    from simulation.isaaclab.stair_official_verify import update_proof
    proof_dir = root / "warmup-proof"
    proof_dir.mkdir(exist_ok=True)
    progress = dict(state["progress"], ppo_updates=1, optimizer_steps=stats["optimizer_steps"], transitions=len(batch["returns"]))
    checkpoint = proof_dir / "candidate.pt"
    atomic_write(checkpoint, lambda f: torch.save(dict(mean_policy=net.state_dict(), critic=critic.state_dict(),
                                                       optimizer=opt.state_dict(), log_std=scale.detach(), progress=progress), f))
    event = dict(event="ppo_update", ppo_updates=1, **stats)
    atomic_write(proof_dir/"progress.jsonl", lambda f: f.write((json.dumps(event)+"\n").encode()))
    proof = update_proof(Path(fixture["parent_path"]), checkpoint, proof_dir)
    if not proof["passed"] or proof["first_update_role"] != "critic_warmup":
        raise ValueError("Official verification rejected the real first warm-up")
    replace_json(proof_dir/"verified.json", proof)
    replace_json(root/"bootstrap-warmup.json", dict(parent_sha256=fixture["parent_sha256"],
                 official_first_update_verification=proof["passed"], official_first_update_role=proof["first_update_role"],
                 sample_sha256=fixture["sample_sha256"], transitions=len(batch["returns"]), episodes=fixture["lanes"],
                 seed=fixture["physics_seed"], actor_sha256_before=before, actor_sha256_after=after,
                 critic_max_abs_change=delta, actor_adam_states=0, critic_adam_states=len(opt.state), stats=stats))


def grade_frozen(root):
    from simulation.isaaclab.stair_entry_evaluation_score import grade
    from simulation.isaaclab.stair_heading_frozen_score import summarize
    compare = json.loads((root / "matched-optimizer.json").read_text())
    result = {}
    rows = {}
    for arm, panel in (("control", "pinned-original"), ("adaptive", "pinned-adaptive")):
        data, meta = grade(root/panel)
        if meta["checkpoint_sha256"] != compare[arm]["checkpoint_sha256"]:
            raise ValueError("Frozen replay checkpoint differs from the PPO fit")
        rows[arm] = data
        result[arm] = dict(
            provenance={k:meta[k] for k in ("seed", "rollout", "update", "checkpoint_sha256", "receipt",
                                             "receipt_sha256", "dataset_sha256")},
            by_course={c:summarize([r for r in data if c == "all" or r["course"] == c])
                       for c in ("all", "up", "down", "continuous")})
    pairs = list(zip(rows["control"], rows["adaptive"], strict=True))
    if result["control"]["provenance"]["seed"] != result["adaptive"]["provenance"]["seed"]:
        raise ValueError("Frozen panel seeds differ")
    result["initial_matches"] = {k:sum(a[k] == b[k] for a,b in pairs) for k in
                                 ("initial_physics_sha256","initial_body_sha256","initial_depth_sha256","config_sha256")}
    if list(result["initial_matches"].values()) != [75]*4:
        raise ValueError(f"Paired frozen conditions differ: {result['initial_matches']}")
    result["paired_changes"] = {
        metric:dict(control_only=sum(a[metric] and not b[metric] for a,b in pairs),
                    adaptive_only=sum(b[metric] and not a[metric] for a,b in pairs),
                    both=sum(a[metric] and b[metric] for a,b in pairs))
        for metric in ("first_stair_observed", "first_collision", "stable_first_support", "safe_complete")}
    result["paired_lanes"] = [dict(slot=a["slot"], course=a["course"], rise_m=a["rise_m"], going_m=a["going_m"],
                                  **{arm:{key:r[key] for key in ("outcome","first_stair_observed","first_collision",
                                                                "stable_first_support","safe_complete","reward")}
                                     for arm,r in (("control",a),("adaptive",b))}) for a,b in pairs]
    replace_json(root/"frozen-optimizer.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--heldout-critic-only", action="store_true")
    p.add_argument("--bootstrap-capture", type=Path)
    p.add_argument("--grade-frozen", action="store_true")
    p.add_argument("--optimizer-factors", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.optimizer_factors:
        compare(args.output.resolve(), args.training.resolve(), factorial=True)
    elif args.grade_frozen:
        grade_frozen(args.output.resolve())
    elif args.bootstrap_capture:
        audit_bootstrap(args.output.resolve(), args.bootstrap_capture.resolve())
    else:
        action = validate_critic if args.heldout_critic_only else compare
        action(args.output.resolve(), args.training.resolve())
