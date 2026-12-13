"""Regrade the support surfaces of one sealed, complete PPO batch."""
import json

import numpy as np
import torch

from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_safe_step_train import rollout_gae


def first_policy_gradient(parent, control, treatment, minibatch_seed):
    """Compare PPO's clipped policy objective before the first Adam step."""
    from simulation.isaaclab.stair_train import CLIP, MINIBATCHES, distribution
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    device = control["reward"].device
    net = StairMeanPolicy().to(device)
    net.load_state_dict(parent["mean_policy"])
    scale = torch.nn.Parameter(parent["log_std"].to(device).clone())
    rng = torch.Generator(device=device).manual_seed(minibatch_seed)
    part = torch.randperm(len(control["reward"]), generator=rng, device=device).tensor_split(MINIBATCHES)[0]
    results = {}
    gradients = []
    for label, batch in (("control", control), ("treatment", treatment)):
        adv = batch["advantage"]
        normalized = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        dist = distribution(net, scale, batch, part)
        ratio = (dist.log_prob(batch["raw_action"][part]) - batch["old_log_prob"][part]).exp()
        loss = -torch.minimum(ratio * normalized[part], ratio.clamp(1.-CLIP, 1.+CLIP) * normalized[part]).mean()
        grad = torch.autograd.grad(loss, [*net.parameters(), scale])
        flat = torch.cat([g.flatten().double() for g in grad])
        results[label] = dict(policy_loss=float(loss.detach()), gradient_l2=float(flat.norm()))
        gradients.append(flat)
    delta = gradients[1] - gradients[0]
    return dict(first_minibatch_rows=len(part), seed=minibatch_seed, **results,
                gradient_difference_l2=float(delta.norm()), gradient_difference_max_abs=float(delta.abs().max()),
                relative_gradient_difference=float(delta.norm() / gradients[0].norm()))


def all_support_batch(batch, receipt, joints):
    record = json.loads(receipt.read_text())
    path = receipt.parent / record["dataset"]["path"]
    if file_sha256(path) != record["dataset"]["sha256"] or record["policy_mode"] != "ppo_sample":
        raise ValueError("Expected a sealed sampled-policy trajectory")
    term = "support_ankle_risk_s"
    names = record["reward_names"]
    surfaces = record["surface_names"]
    column = names.index(term)
    joints_by_name = joints["order_physx"]
    if joints_by_name != record["physics_joint_order"]:
        raise ValueError("Archived PhysX joint order differs from the manifest")
    ankle_ids = [[joints_by_name.index(f"{side}_ankle_{axis}_joint") for axis in ("pitch", "roll")]
                 for side in ("left", "right")]
    lower, upper, speed = [np.asarray(joints[key], dtype=np.float32)
                           for key in ("position_lower_rad", "position_upper_rad", "max_speed_rad_s")]
    with np.load(path, allow_pickle=False) as raw:
        q, dq = raw["physics_q"], raw["physics_dq"]
        risk = np.maximum(1 - np.minimum(q-lower, upper-q) / (.05*(upper-lower)),
                          1 - (speed-np.abs(dq)) / (.20*speed)).clip(0, 1)[:, ankle_ids].max(axis=2)
        loads = raw["physics_foot_surface_load"][:, :, :, 1]
        slots, ticks = raw["physics_slot"], raw["physics_action_tick"]
        action_keys = list(zip(raw["action_slot"].tolist(), raw["action_episode_tick"].tolist(), strict=True))
        terms = raw["action_reward_terms"]
        end_ticks = raw["action_accepted_tick"]
    row_by_key = {key: index for index, key in enumerate(action_keys)}
    batch_keys = list(zip(batch["slot"].tolist(), batch["episode_tick"].tolist(), strict=True))
    if len(row_by_key) != len(action_keys) or len(batch_keys) != len(row_by_key) or set(batch_keys) != set(row_by_key):
        raise ValueError("Incomplete or duplicate action keys")
    order = [row_by_key[key] for key in batch_keys]
    np.testing.assert_array_equal(end_ticks[order], batch["accepted_tick"].cpu().numpy())
    reward = batch["reward"]
    torch.testing.assert_close(reward.new_tensor(sum(terms[order].T)), reward, atol=0, rtol=0)
    n_lanes = len(record["lanes"])
    original_gae, original_target = rollout_gae(batch, reward, n_lanes, .95)
    torch.testing.assert_close(original_gae, batch["advantage"], atol=0, rtol=0)
    torch.testing.assert_close(original_target, batch["returns"], atol=0, rtol=0)

    original = np.zeros(len(action_keys))
    additional = np.zeros_like(original)
    affected = []
    for lane in record["lanes"]:
        cfg = lane["course_geometry"]
        if cfg.get("reward_profile", "legacy") != "legacy":
            raise ValueError("Treatment requires a legacy-reward control collection")
        slot = lane["slot"]
        mask = slots == slot
        rows = [row_by_key[(slot, int(t))] for t in ticks[mask]]
        if lane["course"] == "continuous":
            before = after = loads[mask].sum(axis=2)
        else:
            old_surface = "iic_upper_approach" if lane["course"] == "down" else "iic_tread_1"
            before = loads[mask, :, surfaces.index(old_surface)]
            if lane["course"] == "up" and len([s for s in cfg["surface_names"] if s.startswith("iic_tread_")]) == 1:
                before = before + loads[mask, :, surfaces.index("iic_landing")]
            after = loads[mask].sum(axis=2)
        threshold = lane["support"]["support_threshold_n"]
        factor = cfg["reward_weights"][term] * record["physics_dt_s"]
        old = np.where(before >= threshold, risk[mask], 0.).max(axis=1).astype(np.float64)
        new = np.where(after >= threshold, risk[mask], 0.).max(axis=1).astype(np.float64)
        np.add.at(original, rows, old * factor)
        delta = (new-old)*factor
        np.add.at(additional, rows, delta)
        if np.any(delta):
            affected.append(dict(slot=slot, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                                 changed_physics_ticks=int(np.count_nonzero(delta)), delta=float(delta.sum())))
    np.testing.assert_allclose(original, terms[:, column], atol=1e-8, rtol=1e-5)
    terms = terms.copy()
    terms[:, column] += additional
    adjusted = reward.new_tensor(sum(terms[order].T))
    advantage, returns = rollout_gae(batch, adjusted, n_lanes, .95)
    evidence = dict(affected_slots=affected, total_ankle_delta=float(additional.sum()),
                    changed_physics_ticks=sum(r["changed_physics_ticks"] for r in affected),
                    changed_reward_rows=int((adjusted != reward).sum()), changed_advantage_rows=int((advantage != original_gae).sum()),
                    changed_value_target_rows=int((returns != original_target).sum()),
                    max_abs_advantage_delta=float((advantage-original_gae).abs().max()),
                    max_abs_control_term_replay_error=float(np.abs(original - (terms[:, column] - additional)).max()))
    return dict(batch, reward=adjusted, advantage=advantage, returns=returns), evidence
