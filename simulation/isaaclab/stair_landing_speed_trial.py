"""Isolated one-update A/B on the horizontal sole speed immediately before load transfer."""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer
from simulation.isaaclab.stair_contact_motion import MATERIAL, RULE_IDS, configured_estimator, rotation_wxyz
from simulation.isaaclab.stair_safe_step_train import rollout_gae
from simulation.isaaclab.stair_train import atomic_write, file_digest, make_critic, ppo_update, replace_json
from simulation.isaaclab.stair_verification import actor_digest
from simulation.isaaclab.stair_width_evaluation import isolated_rollout
from simulation.policy.training_prep.stair_network import StairMeanPolicy


SPEC = dict(speed_floor_m_s=.20, unloaded_ticks_before_touch=10, cost_per_m_s=.02, cap_excess_m_s=2.)
MODEL = Path("/workspace/stair-model")


def touchdown_events(receipt):
    record = json.loads(receipt.read_text())
    if record["status"] != "recorded" or record["archive_kind"] != "all_started_episodes":
        raise ValueError("Expected a sealed full-rollout archive")
    data = receipt.parent / record["dataset"]["path"]
    if file_digest(data) != record["dataset"]["sha256"]:
        raise ValueError("Physical archive differs from receipt")
    with np.load(data, allow_pickle=False) as archive:
        a = {key: archive[key] for key in ("physics_slot", "physics_foot_surface_load", "physics_foot_pose",
             "physics_foot_vel", "contact_slot", "contact_points", "contact_sensor_id", "contact_accepted_tick",
             "action_slot", "action_terminal_cause", "action_accepted_tick")}
    events = []
    for lane in record["lanes"]:
        slot = lane["slot"]
        hits = np.flatnonzero(a["action_slot"] == slot)
        if (len(hits) != lane["policy_steps"] or not hits.size
                or a["action_terminal_cause"][hits[-1]] != lane["outcome"]
                or int(a["action_accepted_tick"][hits[-1]]) != lane["accepted_ticks"]
                or lane["support"]["slip_rule_id"] != RULE_IDS[MATERIAL]
                or not lane["outcome"] or lane["outcome"] == "collector_cut"
                or lane["support"]["outcome"] != lane["outcome"]
                or lane["support"]["accepted_steps"] != lane["accepted_ticks"]):
            raise ValueError("Treatment requires fully terminated material-displacement rollouts")
        samples = a["physics_slot"] == slot
        loads = a["physics_foot_surface_load"][samples, :, :, 1].sum(axis=2)
        pose = np.concatenate(([lane["initial_state"]["foot_pose"]], a["physics_foot_pose"][samples]))
        twist = np.concatenate(([lane["initial_state"]["foot_vel"]], a["physics_foot_vel"][samples]))
        indices = a["contact_slot"] == slot
        points, bodies = a["contact_points"][indices], a["contact_sensor_id"][indices]
        ticks = a["contact_accepted_tick"][indices]
        for foot in (0, 1):
            loaded = loads[:, foot] >= lane["support"]["support_threshold_n"]
            quiet = SPEC["unloaded_ticks_before_touch"]
            for i in np.flatnonzero(loaded & ~np.r_[False, loaded[:-1]]):
                if i < quiet or loaded[i-quiet:i].any():
                    continue
                rows = points[(bodies == foot) & (ticks == i+1) & (points[:,0] > 0) & (points[:,6] >= .95)]
                if not len(rows) or not np.isclose(rows[:,0].sum(), loads[i,foot], rtol=1e-6):
                    raise ValueError("Landing load lacks matching raw contact points")
                # Attach this tick's contact positions to the foot, then evaluate those material
                # marks using the foot twist immediately before impact and the prior orientation.
                p0, p1 = pose[i, foot], pose[i+1, foot]
                offset = (rows[:,1:4] - p1[:3]) @ rotation_wxyz(p1[3:]) @ rotation_wxyz(p0[3:]).T
                v = twist[i, foot, :3] + np.cross(twist[i, foot, 3:], offset)
                normals = rows[:,4:7]
                v -= normals * (v * normals).sum(axis=1, keepdims=True)
                speed = float(np.average(np.linalg.norm(v, axis=1), weights=rows[:,0]))
                cost = -SPEC["cost_per_m_s"] * min(SPEC["cap_excess_m_s"], max(0., speed - SPEC["speed_floor_m_s"]))
                events.append(dict(slot=slot, foot=foot, tick=int(i+1), preimpact_m_s=speed,
                                   normal_load_n=float(loads[i,foot]), reward_delta=cost))
    return events


def collect(root, parent, digest, seed):
    collection = root / "collection.json"
    if not collection.is_file():
        common = root / "common"
        common.mkdir(exist_ok=True)
        reports, meta = isolated_rollout(common, MODEL, "touchdown-common", seed, "ppo_sample", 75,
                parent, digest, command_experiment=dict(seed=seed, rollout=0, mode="random-speed-entry-v3"),
                save_ppo_batch=True)
        archive = meta["episode_archive"]
        receipt = common / "partial-traces" / archive["receipt_path"]
        batch = Path(meta["width_evaluation_dir"]) / "samples.npz"
        if archive["receipt_sha256"] != file_digest(receipt) or len(reports) != 75:
            raise ValueError("Incomplete shared physical training batch")
        replace_json(collection, dict(parent_sha256=digest, seed=seed, protocol=SPEC, receipt=str(receipt),
                    receipt_sha256=file_digest(receipt), batch=str(batch), batch_sha256=file_digest(batch),
                    outcomes=dict(Counter(row["outcome"] for row in reports))))
    return json.loads(collection.read_text())


def train(root, parent, digest, seed, parent_update, *, collect_only=False):
    with (root/".collection.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        info = collect(root, parent, digest, seed)
    if collect_only:
        return
    batch_path, receipt = Path(info["batch"]), Path(info["receipt"])
    if (info["parent_sha256"] != digest or info["batch_sha256"] != file_digest(batch_path)
            or info["receipt_sha256"] != file_digest(receipt) or info["seed"] != seed or info["protocol"] != SPEC):
        raise ValueError("The sealed A/B inputs changed")
    with np.load(batch_path, allow_pickle=False) as archive:
        rng = torch.from_numpy(archive["ppo_cuda_rng"])
        batch = {key: torch.from_numpy(archive[key]).cuda() for key in archive.files if key != "ppo_cuda_rng"}
    events = touchdown_events(receipt)
    slots, first, last = [batch[key].cpu().numpy() for key in ("slot", "episode_tick", "accepted_tick")]
    delta = np.zeros(len(slots))
    for e in events:
        dest = np.flatnonzero((slots == e["slot"]) & (first < e["tick"]) & (last >= e["tick"]))
        if len(dest) != 1:
            raise ValueError("Touchdown does not have one generating action")
        delta[dest[0]] += e["reward_delta"]
    if delta.min() >= 0:
        raise ValueError("No measured fast landing in this batch")
    replace_json(root/"touchdowns.json", dict(protocol=SPEC, events=events))
    weights = torch.load(parent, map_location="cpu", weights_only=True)
    if weights["progress"]["ppo_updates"] != parent_update:
        raise ValueError("Unexpected parent PPO update")
    result = {}
    for arm in ("control", "treatment"):
        target = root / f"{arm}.pt"
        actor, critic = StairMeanPolicy().cuda(), make_critic("cuda:0")
        actor.load_state_dict(weights["mean_policy"], strict=True)
        critic.load_state_dict(weights["critic"], strict=True)
        scale = torch.nn.Parameter(weights["log_std"].cuda().clone())
        optim = torch.optim.Adam([*actor.parameters(), *critic.parameters(), scale])
        restore_ppo_optimizer(optim, deepcopy(weights["optimizer"]), actor, critic, scale)
        torch.cuda.set_rng_state(rng)
        reward = batch["reward"] if arm == "control" else batch["reward"] + batch["reward"].new_tensor(delta)
        adv, returns = rollout_gae(batch, reward, 75, .95)
        if arm == "control":
            torch.testing.assert_close(adv, batch["advantage"], rtol=0, atol=0)
            torch.testing.assert_close(returns, batch["returns"], rtol=0, atol=0)
        stats = ppo_update(actor, critic, scale, optim, dict(batch, reward=reward, advantage=adv, returns=returns))
        progress = dict(weights["progress"], ppo_updates=parent_update+1, status="isolated_touchdown_comparison")
        progress["optimizer_steps"] += stats["optimizer_steps"]
        progress["transitions"] += len(delta)
        state = dict(mean_policy=actor.state_dict(), critic=critic.state_dict(), optimizer=optim.state_dict(),
                     log_std=scale.detach(), cuda_rng=torch.cuda.get_rng_state(), torch_rng=weights["torch_rng"],
                     progress=progress, parent_sha256=digest, experiment_arm=arm)
        atomic_write(target, lambda stream: torch.save(state, stream))
        result[arm] = dict(path=str(target), sha256=file_digest(target), actor_sha256=actor_digest(actor.state_dict()),
                           stats=stats, reward_sum=float(reward.double().sum()))
        if arm == "control":
            rng_after = state["cuda_rng"]
        elif (stats["optimizer_steps"] != result["control"]["stats"]["optimizer_steps"]
              or not torch.equal(rng_after, state["cuda_rng"]) or result[arm]["actor_sha256"] == result["control"]["actor_sha256"]):
            raise ValueError("Unequal optimizer budgets, unequal random draws, or unchanged treatment")
    result.update(parent_sha256=digest, parent_update=parent_update, episodes=75, transitions=len(delta), seed=seed,
                  batch_sha256=info["batch_sha256"], physical_receipt_sha256=info["receipt_sha256"],
                  penalized_actions=int((delta<0).sum()), reward_delta=float(delta.sum()), protocol=SPEC)
    replace_json(root/"matched-ppo.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--parent-update", required=True, type=int)
    p.add_argument("--collect-only", action="store_true", help="Seal the shared sampled batch without optimizing")
    p.add_argument("--seed", type=int, default=31001)
    args = p.parse_args()
    if configured_estimator() != MATERIAL or file_digest(args.parent) != args.sha256:
        raise ValueError("Expected calibrated material detector and sealed common parent")
    args.study.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    train(args.study, args.parent, args.sha256, args.seed, args.parent_update, collect_only=args.collect_only)
