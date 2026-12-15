# Author: Codex (IIC)
"""Train or continue PPO on the guarded Isaac stair courses."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from itertools import count
import json
import math
import os
import pickle
import random
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import kl_divergence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simulation.isaaclab.preflight import verify_gpu
from simulation.isaaclab.prepare_usd import LAYERS
from simulation.isaaclab.stair_course import (
    GAIT_RULE_ID, HAZARDS, HEIGHTS_M, HOLD_STEPS, KINDS, LEGACY_GAIT_RULE_ID, PHYSICS_DT, POLICY_STEPS,
    GEOMETRY_PROFILE, TRAIN_GOINGS_M, geometry_batch as initial_batch, strict_course_report_valid,
)
from simulation.isaaclab.stair_ppo_optimizer import (
    ADAPTIVE_MODES, BACKTRACK as ADAPTIVE_BACKTRACK, MINIBATCH_KL_FACTOR, MODE as OFFICIAL_OPTIMIZER,
    POLICY_LR_MIN, PREVIOUS_SCALE_LR, PREVIOUS_SPLIT_MODE, SCALE_LR_MIN, SYMMETRY_MODE, limits_for, adaptive_settings, bound_log_std, current_layout,
    finish_adaptive_step, gaussian_shift, is_adaptive, max_halvings, rejected_groups, restore_ppo_optimizer,
    split_official_optimizer,
)
from simulation.isaaclab.stair_symmetry import COEFFICIENT as MIRROR_COEFFICIENT, MIRROR, configured_symmetry, mirror_settings, stair_mirror
from simulation.isaaclab.stair_dynamics import configured_reset_profile, configured_dynamics, training_armature_profile
from simulation.isaaclab.stair_domain import domain_profile
from simulation.isaaclab.stair_signal_config import ppo_discount
from simulation.isaaclab.stair_resume_contract import compatible_resume_course
from simulation.isaaclab.stair_disk_recovery import wait_for_archive_space
from simulation.isaaclab.stair_contact_motion import LEGACY, RULE_IDS, configured_estimator
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_smoke import USD, json_value, write_json
from simulation.isaaclab.stair_verification import actor_digest, canonical_digest, robust_plan, validate_verification
from simulation.policy.training_prep.ppo_rollout import raw_action_distribution
from simulation.policy.training_prep.stair_network import StairMeanPolicy

LEARNING_RATE = 3e-4
CLIP = .2
EPOCHS = 5
MINIBATCHES = 4
TARGET_KL = .01
PPO_MAX_ATTEMPTS = 6
PPO_BACKTRACK_FACTOR = .25
ENTROPY_COEFFICIENT = .006
INITIAL_STD = .05
LEGACY_COURSE_SHA256 = "40af88a91c7f7c51bec868b6898009e5592520a616f0ec445bcb070992743446"
GAIT_CHECKPOINT_PREFIX = f"checkpoint-{GAIT_RULE_ID}"
GAIT_COMPLETION = f"{GAIT_CHECKPOINT_PREFIX}-complete"
ROBUST_COMPLETION = f"{GAIT_CHECKPOINT_PREFIX}-robust-complete"


class PPOUpdateRejected(RuntimeError):
    """All KL candidates were rejected and the pre-update state was restored."""


def distribution(net, log_std, batch, indices):
    mean = net(batch["body_history"][indices], batch["depth_history"][indices])
    return raw_action_distribution(mean, log_std)


def collected_decisions(batch):
    """Recover the actor's original GEMM shapes for exact likelihood replay."""
    ticks, slots, terminal = (batch[name].detach().cpu().numpy() for name in ("episode_tick", "slot", "terminal"))
    if ticks.ndim != 1 or not len(ticks) or slots.shape != ticks.shape or terminal.shape != ticks.shape:
        raise ValueError("Incomplete parallel decision identity")
    if "decision_width" in batch:
        width = batch["decision_width"]
        if width <= 0 or len(ticks) % width or not np.all(slots.reshape(-1, width) == np.arange(width)):
            raise ValueError("Invalid fixed-width sequential decision identity")
        clocks = ticks.reshape(-1, width)
        expected = np.where(terminal.reshape(-1, width)[:-1], 0, clocks[:-1] + POLICY_STEPS)
        if not np.array_equal(clocks[1:], expected):
            raise ValueError("Episode clocks disagree with sequential auto-resets")
        return [slice(start, start + width) for start in range(0, len(ticks), width)]
    starts = np.r_[0, np.flatnonzero(ticks[1:] != ticks[:-1]) + 1]
    if not np.array_equal(ticks[starts], np.arange(len(starts)) * POLICY_STEPS):
        raise ValueError("Invalid vector decision sequence during raw-policy replay")
    ends = np.r_[starts[1:], len(ticks)]
    active = np.arange(ends[0])
    groups = []
    for start, end in zip(starts, ends):
        group = slice(int(start), int(end))
        if not np.array_equal(slots[group], active):
            raise ValueError("Active lanes disagree with terminal masks during raw-policy replay")
        active = active[~terminal[group]]
        groups.append(group)
    return groups


def check_behavior_log_prob(net, log_std, batch, logp):
    """Validate every raw action at the original tolerance, retrying the collection GEMM shapes when needed."""
    original = batch["old_log_prob"]
    tol = 3e-4
    chunk_error = (logp - original).abs().max().item()
    mode = "batched"
    if (math.isfinite(chunk_error) and chunk_error > tol
            and all(name in batch for name in ("episode_tick", "slot", "terminal"))):
        groups = collected_decisions(batch)
        logp = torch.cat([distribution(net, log_std, batch, group).log_prob(batch["raw_action"][group])
                          for group in groups])
        mode = "collected_decisions"
    torch.testing.assert_close(logp, original, rtol=0., atol=tol)
    return dict(pre_update_log_prob_max_abs_error=(logp - original).abs().max().item(),
                pre_update_chunk_log_prob_max_abs_error=chunk_error, pre_update_log_prob_replay=mode)


def rollout_reference(net, log_std, batch, means=None):
    """Seal the Gaussian used to split KL and bound log scale for this whole rollout."""
    if means is None:
        with torch.no_grad():
            parts = torch.arange(len(batch["raw_action"]), device=log_std.device).split(512)
            means = [distribution(net, log_std, batch, part).mean for part in parts]
    return dict(batch, rollout_mean=torch.cat(means), rollout_log_std=log_std.detach().clone())


class MinibatchKLRejected(RuntimeError):
    def __init__(self, kl, completed_steps, shift):
        super().__init__(f"Minibatch KL {kl} after {completed_steps} tentative Adam steps")
        self.kl = kl
        self.completed_steps = completed_steps
        self.shift = shift


def fit_ppo(net, critic, log_std, optimizer, batch, indices, advantages, teacher_mean=None):
    parameters = [*net.parameters(), *critic.parameters(), log_std]
    adaptive = is_adaptive(optimizer)
    warmup = adaptive and optimizer.param_groups[0]["warmup_remaining"] > 0
    split = current_layout(optimizer)
    previous_split = optimizer.param_groups[0].get("schedule") == PREVIOUS_SPLIT_MODE
    if split and "rollout_log_std" not in batch:
        batch = rollout_reference(net, log_std, batch)
    group = optimizer.param_groups[0]
    profile = group.get("symmetry_profile", "off")
    mirror = stair_mirror(log_std.device, log_std.dtype) if profile == MIRROR and not warmup else None
    anchor_metrics = []
    mirror_metrics = []
    max_log_std_change = limits_for(group["schedule"])[1] if split else None
    metrics = []
    target_kl_reached = False
    for _ in range(EPOCHS):
        permutation = indices[torch.randperm(len(indices), device=indices.device)]
        for part in permutation.tensor_split(MINIBATCHES):
            policy = distribution(net, log_std, batch, part)
            log_ratio = policy.log_prob(batch["raw_action"][part]) - batch["old_log_prob"][part]
            kl = (torch.expm1(log_ratio) - log_ratio).mean()
            if (split or previous_split) and not warmup:
                observed = kl.detach().item()
                if not math.isfinite(observed) or observed > MINIBATCH_KL_FACTOR * TARGET_KL:
                    shift = (gaussian_shift(batch["rollout_mean"][part], policy.mean, batch["rollout_log_std"], log_std)
                             if split else {})
                    raise MinibatchKLRejected(observed, len(metrics), shift)
            ratio = log_ratio.exp()
            value = critic(batch["critic_input"][part]).reshape(-1)
            old_value = batch["value"][part]
            target = batch["returns"][part]
            clipped_value = old_value + (value - old_value).clamp(-CLIP, CLIP)
            value_loss = 0.5 * torch.maximum((value - target).square(), (clipped_value - target).square()).mean()
            adv = advantages[part]
            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1. - CLIP, 1. + CLIP) * adv).mean()
            entropy = policy.entropy().mean()
            loss = policy_loss + value_loss - ENTROPY_COEFFICIENT * entropy
            if "official_mean" in batch:
                delta = (policy.mean - batch["official_mean"][part]) / INITIAL_STD
                anchor = .5 * batch["anchor_coef"] * delta.square().mean()
                loss = loss + anchor
                anchor_metrics.append((len(part), anchor.detach().item(), abs(policy_loss.detach().item())))
            if mirror is not None:
                normalized_mse, raw_mse = mirror.mean_loss(net, batch["body_history"][part], batch["depth_history"][part],
                                                           policy.mean, batch["rollout_log_std"])
                loss = loss + MIRROR_COEFFICIENT * normalized_mse
                mirror_metrics.append((len(part), normalized_mse.detach().item(), raw_mse.item()))
            if teacher_mean is not None:
                # Use the original actor's prediction on these student observations.
                # A Huber loss in units of the sealed Gaussian's standard deviation
                # bounds each joint's imitation gradient at one inverse standard deviation.
                error = (policy.mean - teacher_mean[part]) / batch["teacher_scale"]
                per_row = nn.functional.smooth_l1_loss(
                    error, torch.zeros_like(error), reduction="none"
                ).sum(dim=1)
                loss = loss + (per_row * batch["before_first_riser"][part]).mean()
            if not all(torch.isfinite(t).item() for t in (loss, kl)):
                raise RuntimeError("Nonfinite PPO loss or KL")
            # The legacy optimizer stops after its last accepted minibatch.
            if not adaptive and kl.item() > TARGET_KL and metrics:
                target_kl_reached = True
                break
            optimizer.zero_grad(set_to_none=True)
            (value_loss if warmup else loss).backward()
            if adaptive:
                norms = [nn.utils.clip_grad_norm_(group["params"], 1., error_if_nonfinite=True)
                         for group in optimizer.param_groups]
                norm = torch.linalg.vector_norm(torch.stack([n.to(value.device) for n in norms]))
            else:
                norm = nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            if split or previous_split:
                if split:
                    bound_log_std(log_std, batch["rollout_log_std"], max_log_std_change)
                else:
                    bound_log_std(log_std)
            if not all(p.isfinite().all().item() for p in parameters):
                raise RuntimeError("Nonfinite PPO parameters")
            metrics.append([policy_loss.item(), value_loss.item(), entropy.item(), kl.item(),
                            ((ratio - 1.).abs() > CLIP).float().mean().item(), norm.item()])
        if target_kl_reached:
            break

    labels = ("policy_loss", "value_loss", "entropy", "approx_kl", "ratio_clip_fraction", "grad_norm")
    stats = dict(zip(labels, np.mean(metrics, axis=0).tolist()))
    if anchor_metrics:
        count = sum(n for n, _, _ in anchor_metrics)
        weighted = sum(n * a for n, a, _ in anchor_metrics) / count
        magnitude = sum(n * p for n, _, p in anchor_metrics) / count
        stats.update(official_anchor_loss=weighted, policy_loss_abs_mean=magnitude,
                     official_anchor_to_policy_abs=weighted / magnitude if magnitude else None,
                     official_anchor_to_abs_policy_loss=weighted / abs(stats["policy_loss"]) if stats["policy_loss"] else None,
                     official_anchor_coef=batch["anchor_coef"])
    if group.get("schedule") == SYMMETRY_MODE:
        samples = sum(n for n, _, _ in mirror_metrics)
        stats.update(symmetry_profile=profile, symmetry_evaluated_rows=samples,
                     symmetry_coefficient=MIRROR_COEFFICIENT if profile == MIRROR else 0.,
                     symmetry_normalized_mse=sum(n*m for n, m, _ in mirror_metrics)/samples if samples else None,
                     symmetry_raw_mse=sum(n*m for n, _, m in mirror_metrics)/samples if samples else None)
    stats.update(optimizer_steps=len(metrics), target_kl_reached=target_kl_reached)
    return stats


def ppo_update(net, critic, log_std, optimizer, batch, *, teacher=None, official_reference=None, anchor_coef=0.):
    """Commit a PPO update only after checking its KL on the complete sealed rollout."""
    count = len(batch["raw_action"])
    if count < MINIBATCHES:
        raise RuntimeError(f"Too few valid transitions in PPO batch: {count}")
    device = batch["raw_action"].device
    indices = torch.arange(count, device=device)
    parts = indices.split(512)
    with torch.no_grad():
        if official_reference is not None:
            target = torch.cat([official_reference(batch["body_history"][p], batch["depth_history"][p]) for p in parts])
            batch = dict(batch, official_mean=target, anchor_coef=anchor_coef)
        previous = [distribution(net, log_std, batch, part) for part in parts]
        logp = torch.cat([policy.log_prob(batch["raw_action"][part])
                          for policy, part in zip(previous, parts)])
        likelihood_check = check_behavior_log_prob(net, log_std, batch, logp)
        if current_layout(optimizer):
            batch = rollout_reference(net, log_std, batch, [policy.mean for policy in previous])
        teacher_mean = None
        teacher_stats = {}
        if teacher is not None:
            teacher_mean = torch.cat([teacher(batch["body_history"][p], batch["depth_history"][p]) for p in parts])
            if not torch.isfinite(teacher_mean).all():
                raise RuntimeError("Nonfinite approach teacher prediction")
            batch = dict(batch, teacher_scale=log_std.detach().exp())
            mask = batch["before_first_riser"]
            teacher_stats["teacher_approach_rows"] = int(mask.sum().item())
            if mask.any():
                old_means = torch.cat([item.mean for item in previous])
                teacher_stats["teacher_approach_rmse_before"] = float((old_means[mask] - teacher_mean[mask]).square().mean().sqrt())
    advantage = batch["advantage"]
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    parameters = [*net.parameters(), *critic.parameters(), log_std]
    baseline = [parameter.detach().clone() for parameter in parameters]
    prior_optimizer = deepcopy(optimizer.state_dict())
    cpu_rng = torch.get_rng_state()
    device_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    python_rng, numpy_rng = random.getstate(), np.random.get_state()

    def rollback():
        with torch.no_grad():
            for parameter, value in zip(parameters, baseline, strict=True):
                parameter.copy_(value)
        optimizer.load_state_dict(deepcopy(prior_optimizer))
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        if device_rng is not None:
            torch.cuda.set_rng_state(device_rng, device)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)

    starting_head = net.actor[-1].weight.detach().clone()
    rejected = []
    adaptive = is_adaptive(optimizer)
    proposed = float(optimizer.param_groups[0]["lr"])
    split = current_layout(optimizer)
    previous_split = optimizer.param_groups[0].get("schedule") == PREVIOUS_SPLIT_MODE
    proposed_scale = float(optimizer.param_groups[2]["lr"]) if split or previous_split else None
    warmup = adaptive and optimizer.param_groups[0]["warmup_remaining"] > 0
    attempts = PPO_MAX_ATTEMPTS
    if adaptive:
        # Always admit a proposal at the configured minimum before discarding an
        # entire on-policy batch, including when the durable rate has recovered.
        attempts = 1 + max_halvings(proposed, POLICY_LR_MIN)
        if split:
            # Attribution may select different groups on successive attempts.
            attempts += max_halvings(proposed_scale, SCALE_LR_MIN)
    for attempt in range(attempts):
        rejection = {"learning_rate": float(optimizer.param_groups[0]["lr"])}
        shift = {}
        if split or previous_split:
            rejection["log_std_lr"] = float(optimizer.param_groups[2]["lr"])
        try:
            stats = fit_ppo(net, critic, log_std, optimizer, batch, indices, advantage, teacher_mean)
            with torch.no_grad():
                updated = [distribution(net, log_std, batch, part) for part in parts]
                exact_kl = torch.cat([kl_divergence(old, new) for old, new in zip(previous, updated)]).mean().item()
                if split:
                    shift = gaussian_shift(batch["rollout_mean"], torch.cat([policy.mean for policy in updated]),
                                           batch["rollout_log_std"], log_std)
            rejection.update(reason="full_rollout_kl", exact_kl=exact_kl if math.isfinite(exact_kl) else None,
                             discarded_minibatches=stats["optimizer_steps"])
        except MinibatchKLRejected as early:
            shift = early.shift
            exact_kl = None
            rejection.update(reason="minibatch_kl", exact_kl=None,
                             minibatch_kl=early.kl if math.isfinite(early.kl) else None,
                             discarded_minibatches=early.completed_steps)
        except Exception:
            rollback()
            raise
        if exact_kl is not None and math.isfinite(exact_kl) and exact_kl <= TARGET_KL:
            accepted_rate = float(optimizer.param_groups[0]["lr"])
            # Recover the step size gradually after a backtrack. Each following
            # proposal is still checked against the same full-rollout KL limit.
            if adaptive:
                if split or previous_split:
                    teacher_stats.update(accepted_log_std_lr=optimizer.param_groups[2]["lr"],
                                         proposed_log_std_lr=proposed_scale, **shift,
                                         min_action_std=log_std.detach().exp().min().item(),
                                         max_action_std=log_std.detach().exp().max().item())
                finish_adaptive_step(optimizer, proposed, exact_kl, TARGET_KL, rejected)
                if split or previous_split:
                    teacher_stats["next_log_std_lr"] = optimizer.param_groups[2]["lr"]
                teacher_stats.update(optimizer_schedule=optimizer.param_groups[0]["schedule"], proposed_policy_lr=proposed,
                                     critic_lr=optimizer.param_groups[1]["lr"], critic_only=warmup,
                                     warmup_rollouts_remaining=optimizer.param_groups[0]["warmup_remaining"])
            elif teacher is not None:
                factor = min(1.5, max(.8, math.sqrt(.75 * TARGET_KL / max(exact_kl, 1e-12))))
                for group in optimizer.param_groups:
                    group["lr"] = min(LEARNING_RATE, group["lr"] * factor)
            if teacher_mean is not None and teacher_stats["teacher_approach_rows"]:
                new_means = torch.cat([item.mean for item in updated])
                teacher_stats["teacher_approach_rmse_after"] = float((new_means[mask] - teacher_mean[mask]).square().mean().sqrt())
            return dict(stats, **likelihood_check,
                        post_update_exact_kl=exact_kl, rejected_ppo_candidates=rejected,
                        **teacher_stats,
                        learning_rate=accepted_rate, next_learning_rate=float(optimizer.param_groups[0]["lr"]),
                        max_actor_head_change=float((net.actor[-1].weight.detach() - starting_head).abs().max()),
                        mean_action_std=float(log_std.detach().exp().mean()))
        if split:
            rejection.update(**shift, backtrack_groups=rejected_groups(shift))
        rejected.append(rejection)
        rollback()
        if attempt + 1 < attempts:
            if split:
                changed = False
                for group, key, floor in ((optimizer.param_groups[0], "learning_rate", POLICY_LR_MIN),
                                          (optimizer.param_groups[2], "log_std_lr", SCALE_LR_MIN)):
                    rate = rejection[key]
                    if group["role"] in rejection["backtrack_groups"]:
                        reduced = max(floor, rate * ADAPTIVE_BACKTRACK)
                        changed |= reduced < rate
                        rate = reduced
                    group["lr"] = rate
                if not changed:
                    rollback()
                    break
            elif adaptive:
                factor = ADAPTIVE_BACKTRACK ** (attempt + 1)
                optimizer.param_groups[0]["lr"] = max(POLICY_LR_MIN, proposed * factor)
                if previous_split:
                    optimizer.param_groups[2]["lr"] = PREVIOUS_SCALE_LR * factor
            else:
                for group in optimizer.param_groups:
                    group["lr"] *= PPO_BACKTRACK_FACTOR ** (attempt + 1)
    raise PPOUpdateRejected(f"No PPO candidate stayed within KL {TARGET_KL}: {rejected}")


def save_checkpoint(path, net, critic, log_std, optimizer, progress):
    temp = path.with_suffix(".tmp")
    with temp.open("xb") as stream:
        torch.save(dict(
            mean_policy=net.state_dict(), critic=critic.state_dict(), log_std=log_std.detach(),
            optimizer=optimizer.state_dict(), progress=progress, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
        ), stream)
    temp.rename(path)


def atomic_write(path, writer):
    """Replace a file owned by this continual run after fully flushing the replacement."""
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)
    sync_directory(path.parent)


def sync_directory(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def replace_json(path, value):
    body = json.dumps(json_value(value), indent=2, allow_nan=False).encode() + b"\n"
    atomic_write(path, lambda stream: stream.write(body))


def save_rolling_checkpoint(directory, net, critic, log_std, optimizer, progress, *, recovery=None, decision=None,
                            official_initialization=None):
    # Alternate two owned slots so a damaged newest checkpoint has a fallback.
    slot = int(progress["checkpoint_sequence"]) % 2
    path = directory / f"checkpoint-{slot}.pt"
    payload = dict(mean_policy=net.state_dict(), critic=critic.state_dict(), log_std=log_std.detach(),
                   optimizer=optimizer.state_dict(), progress=progress.copy(), torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state())
    if official_initialization is not None:
        payload["official_initialization"] = official_initialization
    if recovery is not None:
        payload["recovery_state"] = recovery.state_dict()
    if decision is not None:
        payload["recovery_decision"] = decision
    atomic_write(path, lambda stream: torch.save(payload, stream))
    return path


def load_rolling_checkpoint(output):
    candidates = []
    failures = []
    for path in sorted((output / "rolling").glob("checkpoint-[01].pt")):
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            candidates.append((int(payload["progress"]["checkpoint_sequence"]), path, payload))
        except Exception as exc:
            failures.append(dict(checkpoint=str(path), error=f"{type(exc).__name__}: {exc}"))
    if not candidates:
        raise ValueError(f"No readable durable continual checkpoint in {output}: {failures}")
    _, path, payload = max(candidates, key=lambda candidate: candidate[0])
    return path, payload, failures


def load_phase_parent(path):
    """Bind the inherited state and its digest to the same immutable open file."""
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    keys = ("mean_policy", "critic", "log_std", "optimizer", "torch_rng", "cuda_rng", "progress")
    if not isinstance(saved, dict) or any(key not in saved for key in keys) or not isinstance(saved["progress"], dict):
        raise ValueError("The geometry phase requires a full continual PPO checkpoint")
    inherited = {}
    for key in ("ppo_updates", "optimizer_steps", "transitions", "rollouts_attempted", "rollout_retries",
                "checkpoint_sequence"):
        value = saved["progress"].get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"Missing or invalid phase parent counter: {key}")
        inherited[key] = value
    parent = dict(path=str(path.resolve()), sha256=digest.hexdigest(),
                  gait_rule_id=saved["progress"].get("gait_rule_id", LEGACY_GAIT_RULE_ID),
                  geometry_profile=saved["progress"].get("geometry_profile"), **inherited)
    for key in ("riser_heights_m", "nominal_eval_envs", "phase_parent_sha256", "phase_start_ppo_updates"):
        if key in saved["progress"]:
            parent[key] = saved["progress"][key]
    # Only tensors and optimizer/RNG state cross the boundary, never the old
    # recovery replay, a challenger decision, or evaluation/finish flags.
    return {key: saved[key] for key in keys if key != "progress"}, parent


def new_phase_progress(parent, physical_envs, nominal_envs):
    lifetime = {key: parent[key] for key in ("ppo_updates", "optimizer_steps", "transitions",
                                             "rollouts_attempted", "rollout_retries")}
    return dict(lifetime, status="starting", geometry_profile=GEOMETRY_PROFILE, riser_heights_m=list(HEIGHTS_M),
                gait_rule_id=GAIT_RULE_ID,
                physical_envs=physical_envs, nominal_eval_envs=nominal_envs,
                checkpoint_sequence=parent["checkpoint_sequence"] + 1,
                phase_parent_sha256=parent["sha256"], phase_start_ppo_updates=parent["ppo_updates"],
                phase_start_optimizer_steps=parent["optimizer_steps"], phase_start_transitions=parent["transitions"])


def check_phase_lineage(progress, manifest):
    expected_parent = (manifest.get("phase_parent") or {}).get("sha256")
    if (progress.get("geometry_profile") != GEOMETRY_PROFILE or progress.get("riser_heights_m") != list(HEIGHTS_M)
            or progress.get("phase_parent_sha256") != expected_parent):
        raise ValueError("Rolling checkpoint does not belong to the recorded geometry phase")


def append_event(path, record, *, bounded=False):
    line = json.dumps(json_value(record), allow_nan=False, separators=(",", ":"))
    if bounded and path.exists() and path.stat().st_size + len(line.encode()) + 1 > 4 * 1024 * 1024:
        # Only two fixed journal generations owned by the new continual run.
        path.replace(path.with_name("progress.previous.jsonl"))
    with path.open("a") as log:
        log.write(line + "\n")
        if bounded:
            log.flush()
            os.fsync(log.fileno())


def complete_conditions(reports, courses):
    required = {(kind, rise, going) for kind in KINDS for rise in HEIGHTS_M for going in TRAIN_GOINGS_M}
    covered = set()
    if len(reports) != len(courses):
        raise RuntimeError("Evaluation did not return exactly one result per course slot")
    for slot, (report, course) in enumerate(zip(reports, courses)):
        key = (report["course"], float(report["rise_m"]), float(report["going_m"]))
        if report.get("slot") != slot or key != (course.kind, course.rise_m, course.going_m) or key not in required:
            raise RuntimeError(f"Evaluation slot course identity mismatch: {key}")
        support = report["support"]
        if (report.get("gait_rule_id") != GAIT_RULE_ID or support.get("gait_rule_id") != GAIT_RULE_ID
                or support.get("gait_checked_ticks") != report["accepted_ticks"]):
            raise RuntimeError(f"Evaluation lacks accepted-step gait checks for slot {slot}")
        if report["outcome"] != "complete":
            continue
        if (support["outcome"] != "complete" or report["accepted_ticks"] <= 0
                or not strict_course_report_valid(support) or support["gait_violation"] is not None
                or support["stopped_s"] + 1e-9 < HOLD_STEPS * PHYSICS_DT
                or (course.up_treads and support["ascent_levels"] != course.steps)
                or (course.down_treads and support["descent_levels"] != course.steps)
                or (course.kind == "continuous" and support["upper_crossed_s"] is None)
                or report.get("rejected_candidate") is not None or report.get("guard_rejected", False)):
            raise RuntimeError(f"Evaluation reported an inconsistent completion: {key}")
        covered.add(key)
    return covered, required


def preserve_milestone(output, checkpoint, name, record):
    """Pin the durable checkpoint inode while its rolling name advances later."""
    destination = output / f"{name}.pt"
    if not destination.exists():
        os.link(checkpoint, destination)
        sync_directory(output)
    if sha256(destination.read_bytes()).hexdigest() == record["checkpoint_sha256"]:
        receipt = output / f"{name}.json"
        if not receipt.exists():
            replace_json(receipt, record)
    elif not (output / f"{name}.json").is_file():
        raise RuntimeError(f"Milestone {destination} lacks the matching evaluation receipt")


CONDITION_FEATURES = ("ascent_levels", "upper_platform_support", "upper_crossing", "descent_levels", "complete")


def condition_witnesses(reports):
    witnesses = {}
    for lane in reports:
        support = lane["support"]
        name = f'{lane["course"]}/{round(lane["rise_m"] * 1000):03d}/{round(lane["going_m"] * 1000):03d}'
        values = (int(support["ascent_levels"]), int(support["upper_support_s"] is not None),
                  int(support["upper_crossed_s"] is not None), int(support["descent_levels"]),
                  int(lane["outcome"] == "complete"))
        witness = {key: lane[key] for key in
                   ("slot", "course", "rise_m", "going_m", "outcome", "accepted_ticks", "policy_steps", "rejected_candidate")}
        witness.update(support=support, progress=dict(zip(CONDITION_FEATURES, values)))
        if "gait_rule_id" in support:
            witness["gait_rule_id"] = support["gait_rule_id"]
        witnesses.setdefault(name, []).append(witness)
    return witnesses


class ConditionMilestones:
    """Pin exact behavior checkpoints and index independently repeated physical milestones."""

    def __init__(self, output, *, interleave=False):
        self.output = output
        self.interleave = interleave
        self.directory = output / "condition-milestones"
        self.index = {}
        self.refresh()

    def refresh(self):
        self.index = {}
        for provisional in self.directory.glob("*/*/.attempt*"):
            confirmation = provisional / "confirmation.json"
            receipt = provisional / "observed.json"
            if confirmation.is_file():
                if json.loads(confirmation.read_text())["confirmed"]:
                    record = json.loads(receipt.read_text())
                    provisional.rename(provisional.with_name(f'{record["run"]}-{record["checkpoint_sha256"]}'))
                else:
                    shutil.rmtree(provisional)
                sync_directory(provisional.parent)
            elif not receipt.is_file():
                shutil.rmtree(provisional)
                sync_directory(provisional.parent)
        for receipt in sorted(self.directory.glob("*/*/*/observed.json")):
            if not receipt.parent.name.startswith(".attempt"):
                self._index_receipt(receipt)
        if self.index:
            replace_json(self.output / "condition-progress.json", self.index)

    def _index_receipt(self, receipt):
        record = json.loads(receipt.read_text())
        modes = self.index.setdefault(record["gait_rule_id"], {})
        if record["mode"] not in modes:
            modes[record["mode"]] = {}
        mode = modes[record["mode"]]
        confirmation = receipt.with_name("confirmation.json")
        confirmed = json.loads(confirmation.read_text())["confirmed"] if confirmation.is_file() else {}
        for condition, features in record["improvements"].items():
            for feature, witness in features.items():
                histories = mode.setdefault(condition, {}).setdefault(feature, {})
                reference = dict(value=witness["progress"][feature], checkpoint=str(receipt.with_name("behavior.pt")),
                                 checkpoint_sha256=record["checkpoint_sha256"], observation=str(receipt),
                                 slot=witness["slot"], episode_progress=witness["progress"])
                if reference["value"] > histories.get("observed", {}).get("value", 0):
                    histories["observed"] = reference
                evidence = confirmed.get(condition, {}).get(feature)
                if evidence is not None and evidence["common_progress"][feature] > histories.get("confirmed", {}).get("value", 0):
                    repeated = evidence["repeated"]
                    histories["confirmed"] = dict(reference, value=evidence["common_progress"][feature],
                                                  common_progress=evidence["common_progress"], confirmation=str(confirmation),
                                                  repeated_slot=repeated["slot"], repeated_episode_progress=repeated["progress"])

    def observe(self, checkpoint, reports, *, gait_rule_id, mode, run, metadata=None, digest=None,
                retry_unconfirmed=True, root_run=None, pass_index=0, full_nominal=False):
        """An ordinal source ID and digest identify the same physics pass across process restarts."""
        digest = digest or file_digest(checkpoint)
        directory = self.directory / gait_rule_id / mode / f"{run}-{digest}"
        receipt = directory / "observed.json"
        if receipt.is_file():
            return receipt
        recorded = self.index.get(gait_rule_id, {}).get(mode, {})
        improvements = {}
        new_observation = False
        witnesses = condition_witnesses(reports)
        for condition, lanes in witnesses.items():
            for feature in CONDITION_FEATURES:
                old = recorded.get(condition, {}).get(feature, {})
                witness = max(lanes, key=lambda lane: (lane["progress"][feature], *lane["progress"].values(), -lane["slot"]))
                value = witness["progress"][feature]
                if value > old.get("confirmed", {}).get("value", 0):
                    improvements.setdefault(condition, {})[feature] = witness
                    new_observation |= value > old.get("observed", {}).get("value", 0)
        if not full_nominal and (not improvements or (not new_observation and not retry_unconfirmed)):
            return None
        if not new_observation and not full_nominal:
            legacy_retry = directory.parent / ".attempt" / "observed.json"
            if self.interleave and legacy_retry.is_file():
                prior = json.loads(legacy_retry.read_text())
                if (prior["run"], prior["checkpoint_sha256"]) == (run, digest):
                    return legacy_retry
            # Each deferred retry needs its own pin while other checks await a turn.
            directory = directory.with_name(f".attempt-{run}-{digest}" if self.interleave else ".attempt")
            receipt = directory / "observed.json"
            if receipt.is_file():
                existing = json.loads(receipt.read_text())
                if (existing["run"], existing["checkpoint_sha256"]) != (run, digest):
                    raise RuntimeError(f"Pending physical repeat must finish before {run}: {receipt}")
                return receipt
        directory.mkdir(parents=True, exist_ok=True)
        pinned = directory / "behavior.pt"
        if not pinned.is_file():
            os.link(checkpoint, pinned)
            for parent in (directory, directory.parent, directory.parent.parent, self.directory, self.output):
                sync_directory(parent)
        if file_digest(pinned) != digest:
            raise RuntimeError(f"Behavior checkpoint digest mismatch for {directory}")
        replace_json(receipt, dict(gait_rule_id=gait_rule_id, mode=mode, run=run, metadata=metadata,
                                   root_run=root_run or run, pass_index=pass_index, observed_witnesses=witnesses,
                                   checkpoint_sha256=digest, improvements=improvements,
                                   **({"full_nominal": True} if full_nominal else {})))
        self.refresh()
        return receipt

    def pending(self, *, oldest_first=False):
        paths = [receipt for receipt in (self.directory / GAIT_RULE_ID).glob("*/*/observed.json")
                 if not receipt.with_name("confirmation.json").is_file()]
        return sorted(paths, key=lambda p: (p.stat().st_mtime_ns, p)) if oldest_first else sorted(paths)

    def observe_repeat(self, receipt, record, reports, metadata):
        if record["gait_rule_id"] != GAIT_RULE_ID:
            return None
        index = record.get("pass_index", 0) + 1
        root_run = record.get("root_run", record["run"])
        return self.observe(receipt.with_name("behavior.pt"), reports, gait_rule_id=record["gait_rule_id"],
                            mode=record["mode"], run=f"{root_run}-pass-{index:03d}", root_run=root_run,
                            pass_index=index, metadata=metadata, digest=record["checkpoint_sha256"],
                            retry_unconfirmed=False)

    def backfill_repeated_observations(self, courses):
        """Recover discoveries from older sealed reports at their verified weights."""
        paths = sorted((self.directory / GAIT_RULE_ID).glob("*/*/confirmation.json"))
        for confirmation in paths:
            receipt = confirmation.with_name("observed.json")
            record = json.loads(receipt.read_text())
            repeat = json.loads(confirmation.read_text())
            if repeat["checkpoint_sha256"] != record["checkpoint_sha256"]:
                raise RuntimeError(f"Mismatched checkpoint for saved stair repeat: {confirmation}")
            reports = witness_reports(repeat["repeated_witnesses"])
            for lane in reports:
                lane.setdefault("gait_rule_id", lane["support"]["gait_rule_id"])
            width = observed_width(record, len(courses))
            complete_conditions(reports, courses if width == len(courses) else initial_batch(width))
            self.observe_repeat(receipt, record, reports, repeat["metadata"])

    def confirm(self, receipt, reports, metadata):
        if receipt is None:
            return
        path = receipt.with_name("confirmation.json")
        if path.is_file():
            return
        record = json.loads(receipt.read_text())
        confirmed = {}
        witnesses = condition_witnesses(reports)
        recorded = self.index.get(record["gait_rule_id"], {}).get(record["mode"], {})
        for condition, features in record["improvements"].items():
            for feature, first in features.items():
                common = [({key: min(value, lane["progress"][key]) for key, value in first["progress"].items()}, lane)
                          for lane in witnesses[condition]]
                shared, repeated = max(common, key=lambda pair: (pair[0][feature], *pair[0].values(), -pair[1]["slot"]))
                prior = recorded.get(condition, {}).get(feature, {}).get("confirmed", {}).get("value", 0)
                if shared[feature] > prior:
                    confirmed.setdefault(condition, {})[feature] = dict(common_progress=shared, repeated=repeated)
        additional = self.observe_repeat(receipt, record, reports, metadata)
        replace_json(path, dict(gait_rule_id=record["gait_rule_id"], mode=record["mode"],
                                checkpoint_sha256=record["checkpoint_sha256"], metadata=metadata,
                                confirmed=confirmed, repeated_witnesses=witnesses))
        self.refresh()
        return additional


def witness_reports(witnesses):
    return sorted((lane for lanes in witnesses.values() for lane in lanes), key=lambda lane: lane["slot"])


def observed_width(record, default):
    """Use the original full cohort for each independent repeat, including pre-resize records."""
    stored = (record.get("metadata") or {}).get("physical_envs")
    witnesses = record.get("observed_witnesses")
    if witnesses is None:
        return default if stored is None else int(stored)
    lanes = witness_reports(witnesses)
    if not lanes or [lane["slot"] for lane in lanes] != list(range(len(lanes))):
        raise ValueError("Milestone lacks the original unbroken sequence of lanes")
    if stored is not None and int(stored) != len(lanes):
        raise ValueError("Milestone physical width and recorded witnesses disagree")
    return len(lanes)


def sample_approach_offsets(seed, rollout, width):
    """Draw each lane's distance without consuming the PPO action or optimizer RNG."""
    rng = random.Random(f"g1-approach-offset-v1/{seed}/{rollout}")
    return [dict(x_m=rng.randint(-200, 200) / 1000., y_m=0., yaw_rad=0.) for _ in range(width)]


def nominal_width(recorded, requested, resize):
    if not isinstance(recorded, dict) or "num_envs" not in recorded:
        raise ValueError("The run lacks a continual-training layout in its manifest")
    geometry_keys = ("geometry_profile", "riser_heights_m", "tread_goings_m", "nominal_envs")
    if any(recorded.get(key) != requested.get(key) for key in geometry_keys):
        raise ValueError("Course geometry or nominal test width changed; use --phase-checkpoint in a new output directory")
    original = dict(recorded)
    if resize:
        original["num_envs"] = requested["num_envs"]
    if original != requested:
        raise ValueError("Resume with the same model, seed, cadence and teacher settings; use --resize-on-resume for a width change")
    return int(recorded.get("nominal_envs", recorded["num_envs"]))


def make_critic(device):
    from simulation.isaaclab.stair_critic_context import make_stair_critic
    return make_stair_critic(device)


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RobustFinish:
    """Nominal repeats queue a frozen candidate for an independently executed battery."""

    def __init__(self, output, emit, model):
        self.output = output
        self.emit = emit
        self.root = output / "verification"
        self.candidates = self.root / "candidates"
        self.candidates.mkdir(parents=True, exist_ok=True)
        self.plan = robust_plan()
        self.plan_sha = canonical_digest(self.plan)
        self.reviews = {}
        self.model = model.resolve(strict=True)
        self.env_yaml_sha = file_digest(self.model / "params/env.yaml")
        path = self.root / "plan.json"
        if not path.is_file():
            replace_json(path, self.plan)
        try:
            self.plan_matches = canonical_digest(json.loads(path.read_text())) == self.plan_sha
        except (OSError, ValueError):
            self.plan_matches = False
        if not self.plan_matches:
            emit(dict(event="robust_plan_changed", plan=str(path), expected_sha256=self.plan_sha))

    def queue(self, checkpoint, nominal):
        if not self.plan_matches or not nominal.get("confirmed"):
            return
        digest = file_digest(checkpoint)
        if digest != nominal.get("checkpoint_sha256") or nominal.get("gait_rule_id") != GAIT_RULE_ID:
            raise RuntimeError("Nominal verification candidate differs from the evaluated policy")
        directory = self.candidates / digest
        candidate_path = directory / "candidate.json"
        if candidate_path.is_file():
            return
        actor = torch.load(checkpoint, map_location="cpu", weights_only=True)["mean_policy"]
        fingerprint = actor_digest(actor)
        if any(json.loads(previous.read_text())["actor_sha256"] == fingerprint
               for previous in self.candidates.glob("*/candidate.json")):
            return
        directory.mkdir(exist_ok=True)
        pinned = directory / "behavior.pt"
        if not pinned.is_file():
            os.link(checkpoint, pinned)
            sync_directory(directory)
            sync_directory(self.candidates)
        candidate = dict(schema=1, plan_sha256=self.plan_sha, checkpoint_sha256=digest,
                         actor_sha256=fingerprint, policy_mode="student_mean", gait_rule_id=GAIT_RULE_ID,
                         model_dir=str(self.model), env_yaml_sha256=self.env_yaml_sha,
                         ppo_updates=nominal["ppo_updates"], nominal_two_reset_confirmation=nominal)
        if file_digest(pinned) != digest:
            raise RuntimeError("Queued stair behavior checkpoint is damaged")
        replace_json(candidate_path, candidate)
        self.emit(dict(event="robust_candidate_queued", candidate=str(candidate_path), checkpoint_sha256=digest,
                       ppo_updates=nominal["ppo_updates"], plan_sha256=self.plan_sha))

    def _curriculum_completion(self, checkpoint, digest):
        marker = self.output / "training-command-curriculum.json"
        if not marker.exists():
            return True, []
        from simulation.isaaclab.stair_width_evaluation import isolated_rollout
        curriculum = json.loads(marker.read_text())
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")["progress"]
        if state.get("training_command_curriculum") != curriculum:
            return False, []
        courses = initial_batch(75)
        records = []
        for schedule_seed in (31002, 31003):
            spec = dict(mode=curriculum["mode"], seed=schedule_seed, rollout=0)
            label = f"completion-{spec['mode']}-{digest[:12]}-{schedule_seed}"
            reports, meta = isolated_rollout(self.output, self.model, label, schedule_seed, "student_mean", 75,
                                             checkpoint, digest, command_experiment=spec)
            covered, required = complete_conditions(reports, courses)
            records.append(dict(command_experiment=spec, safe_complete=sum(r["outcome"] == "complete" for r in reports),
                                trials=len(reports), archive=meta["episode_archive"]))
            if covered != required:
                return False, records
        return True, records

    def verified(self):
        if not self.plan_matches:
            return None
        for receipt in sorted(self.candidates.glob("*/verification.json")):
            key = str(receipt), file_digest(receipt)
            if key in self.reviews:
                continue
            try:
                result = validate_verification(receipt.parent, self.plan)
            except Exception as error:
                self.reviews[key] = False
                self.emit(dict(event="robust_verification_invalid", verification=str(receipt), error=str(error)))
                continue
            self.reviews[key] = result["passed"]
            if result["passed"]:
                checkpoint = receipt.with_name("behavior.pt")
                allowed, checks = self._curriculum_completion(checkpoint, result["checkpoint_sha256"])
                if not allowed:
                    self.emit(dict(event="curriculum_completion_unconfirmed", checkpoint_sha256=result["checkpoint_sha256"],
                                   command_checks=checks))
                    continue
                if checks:
                    result["curriculum_completion_checks"] = checks
                name = f"{ROBUST_COMPLETION}-{result['checkpoint_sha256']}"
                result.update(gait_rule_id=GAIT_RULE_ID, event="robust_verified", confirmed=True,
                              verification=str(receipt), plan=str(self.root / "plan.json"), completion_checkpoint=f"{name}.pt")
                preserve_milestone(self.output, checkpoint, name, result)
                self.emit(result)
                return result
            self.emit(dict(event="robust_verification_below_threshold", verification=str(receipt),
                           checkpoint_sha256=result["checkpoint_sha256"], strata=result["strata"]))
        return None


def pin_trace_checkpoint(output, source, digest):
    directory = output / "trace-checkpoints"
    directory.mkdir(exist_ok=True)
    destination = directory / f"{digest}.pt"
    if not destination.is_file():
        os.link(source, destination)
        sync_directory(directory)
    if file_digest(destination) != digest:
        raise RuntimeError(f"Trace policy checkpoint digest mismatch: {destination}")
    return destination


def service_partial_checks(milestones, checkpoint, repeat, *, interleave, event, receipt=None):
    """Spend at most one pending replay after an optimizer update under the interleaved schedule."""
    if interleave:
        if event == "resume":
            # A full-course run discovered by a past replay keeps its immediate
            # graduation check after interruption. Ordinary partials stay queued.
            for candidate in milestones.pending():
                if json.loads(candidate.read_text()).get("full_nominal"):
                    repeat(candidate, checkpoint)
        elif event == "ppo_update":
            pending = milestones.pending(oldest_first=True)
            if pending:
                repeat(pending[0], checkpoint)
        return
    pending = milestones.pending() if event == "resume" else [receipt]
    for receipt in pending:
        while receipt is not None and not receipt.with_name("confirmation.json").is_file():
            receipt = repeat(receipt, checkpoint)


def run_periodic_evaluation(output, checkpoint, progress, evaluate, courses, report_event, milestones,
                            *, interleave=False):
    index = progress["ppo_updates"]
    digest = file_digest(checkpoint)
    latest = output / "latest-evaluation.json"
    record = json.loads(latest.read_text()) if latest.is_file() else {}
    fresh = (record.get("checkpoint_sha256"), record.get("ppo_updates"), record.get("gait_rule_id")) != (
        digest, index, GAIT_RULE_ID,
    )
    if fresh:
        primary, metadata = evaluate("primary")
        record = dict(event="deterministic_evaluation", ppo_updates=index, checkpoint_sha256=digest,
                      student_only=True, gait_rule_id=GAIT_RULE_ID, primary=primary, primary_metadata=metadata,
                      confirmation=None, confirmation_metadata=None, confirmed=False)
    covered, required = complete_conditions(record["primary"], courses)
    record.update(covered=sorted(covered), required=sorted(required))
    if fresh:
        replace_json(latest, record)
    receipt = milestones.observe(checkpoint, record["primary"], gait_rule_id=GAIT_RULE_ID, mode="deterministic",
                                 run=f"update-{index:08d}", metadata=record["primary_metadata"], digest=digest)
    queued = [receipt] if receipt is not None and not receipt.with_name("confirmation.json").is_file() else []
    adopted_repeat = record.get("adopted_candidate") and record["confirmation"] is not None
    if adopted_repeat:
        complete_conditions(record["confirmation"], courses)
        adopted = milestones.observe(checkpoint, record["confirmation"], gait_rule_id=GAIT_RULE_ID,
                                     mode="deterministic", run=f"update-{index:08d}-adoption-repeat",
                                     metadata=record["confirmation_metadata"], digest=digest, retry_unconfirmed=False)
        if adopted is not None and not adopted.with_name("confirmation.json").is_file():
            queued.append(adopted)
    full_anchor = (record["primary"], record["primary_metadata"]) if covered == required else None
    needs_full_check = not record["confirmed"] and record["confirmation"] is None and full_anchor is not None
    repeats = 0
    while needs_full_check or (queued and not interleave):
        stage = "confirmation" if repeats == 0 else f"confirmation-{repeats + 1:03d}"
        repeats += 1
        repeated, confirmation = evaluate(stage)
        independently_covered, _ = complete_conditions(repeated, courses)
        if queued:
            additional = milestones.confirm(queued.pop(0), repeated, confirmation)
        else:
            additional = milestones.observe(checkpoint, repeated, gait_rule_id=GAIT_RULE_ID, mode="deterministic",
                                            run=f"update-{index:08d}-{stage}", metadata=confirmation,
                                            digest=digest, retry_unconfirmed=False)
        if additional is not None and not additional.with_name("confirmation.json").is_file():
            queued.append(additional)
        if repeats == 1 and not adopted_repeat:
            record.update(confirmation=repeated, confirmation_metadata=confirmation)
        needs_full_check = False
        if independently_covered == required and not record["confirmed"]:
            if full_anchor is None:
                full_anchor = (repeated, confirmation)
                needs_full_check = True
            else:
                record.update(covered=sorted(required), primary=full_anchor[0], primary_metadata=full_anchor[1],
                              confirmation=repeated, confirmation_metadata=confirmation, confirmed=True)
    if record["confirmed"]:
        record.update(confirmation_scope="nominal_two_resets", robust_verified=False)
    if fresh or repeats:
        replace_json(latest, record)
        report_event(dict(event=record["event"], ppo_updates=index, checkpoint_sha256=digest, gait_rule_id=GAIT_RULE_ID,
                          covered=record["covered"], required=record["required"], confirmed=record["confirmed"],
                          confirmation_scope="nominal_two_resets", robust_verified=False))
    coverage = len(record["covered"])
    if coverage and not any((output / f"{GAIT_CHECKPOINT_PREFIX}-coverage-{j:02d}.json").exists()
                            for j in range(coverage, len(required) + 1)):
        preserve_milestone(output, checkpoint, f"{GAIT_CHECKPOINT_PREFIX}-coverage-{coverage:02d}", record)
    if record["confirmed"]:
        preserve_milestone(output, checkpoint, GAIT_COMPLETION, record)
    return record["confirmed"]


def check_recovery_geometry(name, source):
    if name == "challenger":
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        profile = checkpoint.get("geometry_profile") or checkpoint.get("progress", {}).get("geometry_profile")
    else:
        manifest = json.loads(source.read_text())
        profile = manifest.get("geometry_profile")
        if profile == GEOMETRY_PROFILE:
            for row in manifest["demonstrations"]:
                _, course, rise, going, _, _ = json.loads(row["group_id"])
                if course not in KINDS or rise not in HEIGHTS_M or not min(TRAIN_GOINGS_M) <= going <= max(TRAIN_GOINGS_M):
                    raise ValueError("Recovery demonstration contains out-of-phase stairs")
    if profile != GEOMETRY_PROFILE:
        raise ValueError(f"Recovery {name} must belong to geometry profile {GEOMETRY_PROFILE}")


def configure_recovery(output, demos, challenger, *, phase=False):
    path = output / "recovery-config.json"
    existing = json.loads(path.read_text()) if path.is_file() else {}
    configured = {}
    for name, supplied in (("demos", demos), ("challenger", challenger)):
        prior = existing.get(name)
        if supplied is None and prior is None:
            continue
        source = (Path(prior["path"]) if supplied is None else supplied).resolve(strict=True)
        if phase:
            check_recovery_geometry(name, source)
        entry = dict(path=str(source), sha256=sha256(source.read_bytes()).hexdigest())
        if prior is not None and prior != entry:
            if name != "demos" or json.loads(source.read_text()).get("parent_recovery_manifest") != prior:
                raise ValueError(f"Continual {name} source differs from its saved fingerprint")
            from simulation.isaaclab.stair_recovery import read_demo_manifest

            read_demo_manifest(source)
        configured[name] = entry
    if configured and configured != existing:
        if existing:
            archive = output / f"recovery-config-{file_digest(path)}.json"
            if not archive.is_file():
                os.link(path, archive)
                sync_directory(output)
        replace_json(path, configured)
    return configured


def evaluation_metrics(reports, courses):
    covered, required = complete_conditions(reports, courses)
    return dict(covered=sorted(covered), required=sorted(required),
                ordered_supports=sum(int(r["support"]["ascent_levels"]) + int(r["support"]["descent_levels"])
                                     for r in reports),
                hazards=sum(r["outcome"] in HAZARDS for r in reports),
                outcomes=dict(Counter(r["outcome"] for r in reports)))


def improved_evaluation(baseline, trial):
    before, after = ({tuple(condition) for condition in report["covered"]} for report in (baseline, trial))
    if not before <= after:
        return False
    return (before < after or (trial["ordered_supports"] > baseline["ordered_supports"]
                                and trial["hazards"] <= baseline["hazards"]))


def compare_recovery_candidate(baseline_record, candidate, evaluate, courses):
    """Compare separate models on the same reset/scene and require repeated gain."""
    baseline = evaluation_metrics(baseline_record["primary"], courses)
    primary, metadata = evaluate(candidate)
    trial = evaluation_metrics(primary, courses)
    report = dict(baseline=baseline, trial=trial, candidate_primary=primary, candidate_metadata=metadata,
                  accepted=False, reason="no_physics_improvement")
    if not improved_evaluation(baseline, trial):
        return report, None
    repeated, repeated_metadata = evaluate(candidate)
    confirmation = evaluation_metrics(repeated, courses)
    matched = set(map(tuple, trial["covered"])) & set(map(tuple, confirmation["covered"]))
    conservative = dict(covered=sorted(matched),
                        ordered_supports=min(trial["ordered_supports"], confirmation["ordered_supports"]),
                        hazards=max(trial["hazards"], confirmation["hazards"]))
    report.update(confirmation=confirmation, candidate_confirmation=repeated,
                  candidate_confirmation_metadata=repeated_metadata, corroborated=conservative,
                  reason="physics_improvement_not_repeated")
    if not improved_evaluation(baseline, conservative):
        return report, None
    report.update(accepted=True, reason="confirmed_physics_improvement")
    return report, dict(event="deterministic_evaluation", ppo_updates=baseline_record["ppo_updates"], adopted_candidate=True,
                        student_only=True, gait_rule_id=GAIT_RULE_ID, covered=trial["covered"], required=trial["required"],
                        confirmed=matched == set(map(tuple, trial["required"])), primary=primary,
                        primary_metadata=metadata, confirmation=repeated, confirmation_metadata=repeated_metadata)


def promote_student(net, candidate, optimizer):
    """Preserve Adam history for unchanged student parameters and all nonstudent parameters."""
    candidate_params = dict(candidate.named_parameters())
    changed = [parameter for name, parameter in net.named_parameters()
               if not torch.equal(parameter, candidate_params[name])]
    net.load_state_dict(candidate.state_dict(), strict=True)
    cleared = sum(optimizer.state.pop(parameter, None) is not None for parameter in changed)
    return dict(changed_student_parameters=len(changed), cleared_student_moments=cleared)


def publish_recovery_decision(output, checkpoint, decision):
    """Recover the exact evaluation receipts if interrupted after the checkpoint commit."""
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    replace_json(output / "latest-evaluation.json", dict(decision["evaluation"], checkpoint_sha256=digest))
    replace_json(output / "latest-recovery.json", dict(decision["report"], checkpoint_sha256=digest))


def preserve_legacy_gait_receipts(output):
    """Keep old evidence and identify its scope before publishing a new-rule evaluation."""
    paths = [output / name for name in ("latest-evaluation.json", "latest-recovery.json", "checkpoint-complete.json")]
    paths.extend(output.glob("checkpoint-coverage-*.json"))
    legacy = {path.name: sha256(path.read_bytes()).hexdigest() for path in paths
              if path.is_file() and json.loads(path.read_text()).get("gait_rule_id") != GAIT_RULE_ID}
    if not legacy:
        return
    folder = output / "legacy-gait"
    folder.mkdir(exist_ok=True)
    for name, digest in legacy.items():
        destination = folder / f"{digest[:12]}-{name}"
        if not destination.exists():
            os.link(output / name, destination)
    sync_directory(folder)
    receipt = folder / "scope.json"
    snapshots = json.loads(receipt.read_text())["snapshots"] if receipt.is_file() else {}
    snapshots.update({f"{digest[:12]}-{name}": dict(source=name, sha256=digest) for name, digest in legacy.items()})
    replace_json(receipt, dict(gait_rule_id=LEGACY_GAIT_RULE_ID, qualifies_for_current_completion=False,
                               snapshots=snapshots))


def import_legacy_conditions(output, milestones):
    pinned = output.parent / "gait-rule" / "pre-upgrade-records"
    receipts = [*pinned.glob("*/evaluation.json"), *(output / "legacy-gait").glob("*-latest-evaluation.json"),
                *(output / "legacy-gait").glob("*-checkpoint-coverage-*.json"),
                *(output / "legacy-gait").glob("*-checkpoint-complete.json")]
    checkpoints = [*pinned.glob("*/checkpoint.pt"), output.parent / "before-recovery.pt",
                   *(output / "condition-milestones" / LEGACY_GAIT_RULE_ID).glob("*/*/behavior.pt"),
                   *output.glob("checkpoint-*.pt"), *(output / "rolling").glob("checkpoint-[01].pt")]
    reviewed = {}
    records = [(path, json.loads(path.read_text())) for path in receipts]
    paired = output.parent / "paired"
    paired_manifest = paired / "manifest.json"
    if paired_manifest.is_file():
        scene = json.loads(paired_manifest.read_text())
        if scene.get("true_policy_mean") is True and scene.get("teacher_actions") == 0 and scene.get("optimizer_steps") == 0:
            for name in ("bridge", "dagger"):
                source = paired / f"{name}.json"
                if not source.is_file():
                    reviewed[str(source)] = {"status": "evaluation_unavailable"}
                    continue
                evaluation = json.loads(source.read_text())
                identity = scene.get("checkpoints", {}).get(name)
                if identity is None or evaluation.get("checkpoint") != identity:
                    reviewed[str(source)] = {"status": "checkpoint_receipt_mismatch"}
                    continue
                checkpoints.append(Path(identity["path"]))
                records.append((source, dict(student_only=True, checkpoint_sha256=identity["sha256"],
                                             primary=evaluation["lanes"], source_mode=f"paired-{name}",
                                             paired_manifest_sha256=file_digest(paired_manifest))))
    if not records and not reviewed:
        return
    available = {file_digest(path): path for path in checkpoints if path.is_file()}
    for path, record in sorted(records, key=lambda item: item[1].get("ppo_updates", 0)):
        digest = record.get("checkpoint_sha256")
        checkpoint = available.get(digest)
        metadata = dict(source_receipt=str(path), source_sha256=file_digest(path), checkpoint_sha256=digest,
                        ppo_updates=record.get("ppo_updates"), qualifies_for_current_completion=False)
        if record.get("student_only") is not True or record.get("gait_rule_id") == GAIT_RULE_ID:
            reviewed[str(path)] = dict(metadata, status="outside_legacy_student_scope")
        elif checkpoint is None:
            reviewed[str(path)] = dict(metadata, status="matching_checkpoint_unavailable")
        else:
            run = record.get("source_mode") or f'update-{record["ppo_updates"]:08d}'
            metadata.update({key: record[key] for key in ("source_mode", "paired_manifest_sha256") if key in record})
            observed = milestones.observe(checkpoint, record["primary"], gait_rule_id=LEGACY_GAIT_RULE_ID,
                                           mode="deterministic", run=run, metadata=metadata, digest=digest,
                                           retry_unconfirmed=record.get("confirmation") is not None)
            if record.get("confirmation") is not None and observed is not None:
                milestones.confirm(observed, record["confirmation"], metadata)
            reviewed[str(path)] = dict(metadata, status="matched", condition_receipt=str(observed) if observed else None)
    replace_json(output / "legacy-condition-import.json", reviewed)


def check_runtime():
    query = "uuid,name,pci.bus_id,driver_version,memory.total"
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True)
    expected = Path("/workspace/.jsj-g1-gpu-uuid").read_text().strip()
    count = torch.cuda.device_count()
    gpu = verify_gpu(expected, smi, count, torch.cuda.get_device_name(0) if count == 1 else "")
    for name, digest in LAYERS.items():
        if sha256((USD.parent / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"USD checksum mismatch: {name}")
    return gpu


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"), help="Verified environment contract")
    parser.add_argument("--updates", type=int, help="Finite PPO run length, default 20 outside continual mode")
    parser.add_argument("--until-complete", action="store_true", help="Train until a frozen policy passes the independent nominal and held-out verification protocol")
    parser.add_argument("--interleave-partial-checks", action="store_true",
                        help="In continual training, replay one queued partial milestone after each durable PPO update")
    parser.add_argument("--eval-every", type=int, default=5, help="Committed PPO updates between continual evaluations")
    parser.add_argument("--resume", action="store_true", help="Resume the durable state in an existing continual run directory")
    parser.add_argument("--vary-training-approach", action="store_true",
                        help="Vary only the PPO start distance by up to 20 cm per rollout and lane")
    parser.add_argument("--resize-on-resume", action="store_true",
                        help="Use the requested physical training width and keep the original nominal evaluation width")
    parser.add_argument("--policy-steps-per-slot", type=int, help="Optional diagnostic cut shorter than a full task")
    parser.add_argument("--num-envs", type=int, default=1, help="Parallel robot count. One uses the original serial collector.")
    parser.add_argument("--benchmark", action="store_true", help="Collect rollouts and measure throughput without Adam updates")
    parser.add_argument("--comparison-stop-update", type=int,
                        help="End a bounded continual comparison after committing and evaluating this absolute update")
    parser.add_argument("--adaptive-official-ppo", action="store_true",
                        help="Use separate actor/encoder, critic and log-std Adam groups with KL rollback and critic warm-up")
    parser.add_argument("--optimizer-parent-sha256",
                        help="Bind first optimizer migration to this exact durable official checkpoint")
    parser.add_argument("--official-init", action="store_true",
                        help="Fine-tune the verified author ONNX actor and encoder with fresh critic and Adam")
    parser.add_argument("--phase-checkpoint", type=Path,
                        help="Start a fresh geometry phase with lifetime progress, model, optimizer and RNG from a full PPO checkpoint")
    parser.add_argument("--initial-checkpoint", type=Path, help="Continue parameters and Adam state from a saved run")
    parser.add_argument("--approach-teacher", action="store_true", help="Use the verified frozen policy as an auxiliary labeler before the first riser")
    parser.add_argument("--recovery-demos", type=Path, help="DAgger manifest for periodic recovery proposals from student visits")
    parser.add_argument("--challenger", type=Path, help="Evaluate these separately trained student weights once at the next periodic evaluation")
    parser.add_argument("--live-port", type=int, help="Local browser port for the live RTX camera")
    parser.add_argument("--seed", type=int, default=31001)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.device != "cuda:0" or not args.headless or not args.enable_cameras or not Path("/.dockerenv").is_file():
        parser.error("Use --headless --enable_cameras --device cuda:0 in the prepared container")
    if (args.updates is not None and args.updates < 1) or (args.policy_steps_per_slot is not None and args.policy_steps_per_slot <= 50):
        parser.error("Use a positive batch count and allow more than the 50-step standing phase")
    if args.num_envs < 1:
        parser.error("Use a positive number of simulations")
    if args.live_port is not None and (args.num_envs == 1 or not 1024 <= args.live_port <= 65535):
        parser.error("The live viewer needs the parallel collector and an unprivileged port")
    if args.vary_training_approach and (args.num_envs == 1 or not args.until_complete):
        parser.error("Variable training approach requires parallel continual PPO")
    if args.approach_teacher and args.num_envs == 1:
        parser.error("The approach teacher requires the parallel collector")
    if (args.recovery_demos is not None or args.challenger is not None) and not args.until_complete:
        parser.error("Recovery and challenger evaluation require continual training")
    required_width = len(HEIGHTS_M) * len(KINDS) * len(TRAIN_GOINGS_M)
    if args.until_complete and (args.num_envs < required_width or args.updates is not None
                                or args.benchmark or args.policy_steps_per_slot is not None or args.eval_every < 1):
        parser.error(f"Continual training requires at least {required_width} parallel environments, positive evaluation cadence, and full tasks")
    if args.interleave_partial_checks and not args.until_complete:
        parser.error("--interleave-partial-checks requires --until-complete")
    if args.resize_on_resume and not args.resume:
        parser.error("--resize-on-resume requires --resume")
    if args.resume and (not args.until_complete or args.initial_checkpoint is not None):
        parser.error("Resume an existing continual run without an external initial checkpoint")
    if args.comparison_stop_update is not None and (not args.resume or args.comparison_stop_update < 1):
        parser.error("--comparison-stop-update requires a positive target in a resumed continual comparison")
    output = args.output.resolve()
    recorded_manifest = json.loads((output / "manifest.json").read_text()) if args.resume else None
    from simulation.isaaclab.stair_slip import LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID
    material_phase = (recorded_manifest or {}).get("material_phase")
    if bool(material_phase) != (GAIT_RULE_ID == MATERIAL_GAIT_RULE_ID):
        parser.error("Start the prepared material phase with its matching gait and estimator")
    saved_official = (recorded_manifest or {}).get("official_initialization")
    if args.resume and args.official_init and not saved_official:
        parser.error("This resume target was initialized with a different policy")
    official = args.official_init or bool(saved_official)
    if args.optimizer_parent_sha256 and not (args.adaptive_official_ppo and args.resume):
        parser.error("--optimizer-parent-sha256 accompanies a controlled adaptive resume")
    if args.adaptive_official_ppo and not official:
        parser.error("Adaptive official PPO requires the verified official actor and encoder")
    recorded_schedule = (recorded_manifest or {}).get("hyperparameters", {}).get("optimizer_schedule")
    symmetry_profile = configured_symmetry(recorded_manifest)
    desired_schedule = SYMMETRY_MODE if symmetry_profile == MIRROR or recorded_schedule == SYMMETRY_MODE else OFFICIAL_OPTIMIZER
    adaptive_requested = args.adaptive_official_ppo or recorded_schedule in ADAPTIVE_MODES
    if symmetry_profile == MIRROR and (not official or not adaptive_requested
                                       or args.resume and recorded_schedule != SYMMETRY_MODE):
        parser.error("Mirror training requires a v4 official adaptive PPO manifest")
    origin = None
    if official:
        from simulation.isaaclab import stair_official
        if (not args.until_complete or args.initial_checkpoint or args.phase_checkpoint or args.approach_teacher
                or args.recovery_demos or args.challenger or (output / "recovery-config.json").exists()
                or args.eval_every != 5 or required_width != 75):
            parser.error("Official fine-tuning requires teacher-free continual PPO with fixed 75-lane evaluation at 0, 1 and every 5 updates")
        origin = stair_official.provenance(args.model, GAIT_RULE_ID)
        if args.resume and saved_official != origin:
            parser.error("The recorded official initialization or command protocol differs")
    phase_state = None
    phase_parent = None
    if args.phase_checkpoint is not None:
        if (not args.until_complete or args.resume or args.initial_checkpoint or args.recovery_demos or args.challenger):
            parser.error("Start --phase-checkpoint with --until-complete and a fresh output, without prior demos or challenger")
        if args.output.exists():
            parser.error("A new geometry phase requires a new output directory")
        try:
            phase_state, phase_parent = load_phase_parent(args.phase_checkpoint.resolve(strict=True))
        except (OSError, RuntimeError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            parser.error(f"Cannot initialize geometry phase: {exc}")
    if args.until_complete and not args.resume and args.initial_checkpoint is None and phase_parent is None and not official:
        parser.error("Start continual training from an existing checkpoint")
    continual_spec = dict(num_envs=args.num_envs, nominal_envs=required_width, seed=args.seed, eval_every=args.eval_every,
                          approach_teacher=args.approach_teacher, reset_profile=configured_reset_profile(),
                          geometry_profile=GEOMETRY_PROFILE, tread_goings_m=list(TRAIN_GOINGS_M), riser_heights_m=list(HEIGHTS_M),
                          env_yaml_sha256=sha256((args.model / "params/env.yaml").read_bytes()).hexdigest())
    from simulation.isaaclab.stair_dense_signals import dense_profile
    dense = dense_profile()
    if dense != "off":
        if args.num_envs < 2:
            parser.error("Dense training signals require the parallel Isaac collector")
        continual_spec["dense_training_profile"] = dense
    from simulation.isaaclab.stair_contact_curriculum import training_contact_mode
    from simulation.isaaclab.stair_critic_context import MODE as extended_critic_mode, HEADING as heading_critic_mode
    from simulation.isaaclab.stair_heading_phase import HEADING_REWARD_SPEC, heading_profile
    from simulation.isaaclab.stair_straight_exposure import exposure_profile
    from simulation.isaaclab.stair_lane_layout import lane_layout
    from simulation.isaaclab.stair_sensor_trial import stereo_profile
    from simulation.isaaclab.stair_signal_config import reward_profile
    noise = os.environ.get("G1_STAIR_OBS_NOISE", "clean")
    context = os.environ.get("G1_STAIR_CRITIC_CONTEXT", "legacy")
    if context not in ("legacy", extended_critic_mode, heading_critic_mode):
        parser.error("Unknown privileged critic context")
    if args.num_envs == 1 and (noise != "clean" or stereo_profile() != "legacy"):
        parser.error("Versioned stereo filters and actor sensor trials use the parallel camera pipeline")
    heading_mode, exposure = heading_profile(), exposure_profile()
    if exposure != "off" and (args.num_envs < 2 or "entry-pose-v1" not in domain_profile().split(",")):
        parser.error("Mixed straight training requires parallel lanes and entry-pose-v1")
    factors = dict(heading_profile=(heading_mode, HEADING_REWARD_SPEC["mode"]), straight_exposure=(exposure, "off"),
                   critic_context=(context, "legacy"), actor_sensors=(noise, "clean"),
                   stereo_filter=(stereo_profile(), "legacy"), lane_layout=(lane_layout(), "legacy"),
                   training_contact=(training_contact_mode(), "strict"), reward_profile=(reward_profile(), "legacy"),
                   discount=(ppo_discount(), 1.))
    trial_factors = {name: value for name, (value, baseline) in factors.items() if value != baseline}
    if trial_factors:
        continual_spec["signal_factors"] = trial_factors
    dr = domain_profile()
    if dr != "off":
        if args.num_envs < 2:
            parser.error("Stair physics randomization requires parallel Isaac environments")
        continual_spec["domain_randomization"] = dr
    dynamics = configured_dynamics()
    armature_trial = training_armature_profile()
    if armature_trial != "off":
        if args.num_envs < 2 or dynamics["armature"] != "asset":
            parser.error("The training-only armature trial requires parallel collection and the asset nominal armature")
        continual_spec["training_armature_profile"] = armature_trial
    if dynamics["armature"] != "asset" or dynamics["target_limit"] != "position-and-slew":
        continual_spec["dynamics"] = dynamics
    if official:
        continual_spec.update(initialization_mode=stair_official.MODE, command_protocol=origin["command_protocol"])
    if not args.resume:
        output.mkdir(parents=True)
    progress = dict(status="starting", geometry_profile=GEOMETRY_PROFILE, riser_heights_m=list(HEIGHTS_M),
                    ppo_updates=0, optimizer_steps=0, transitions=0, gait_rule_id=GAIT_RULE_ID)
    if args.until_complete:
        progress.update(rollouts_attempted=0, rollout_retries=0, checkpoint_sequence=0)
    if official:
        progress.update(initialization_mode=stair_official.MODE, command_protocol=origin["command_protocol"],
                        physical_envs=args.num_envs, nominal_eval_envs=required_width)
    app = None
    viewer = None
    lock = None
    eval_count = required_width if args.until_complete else args.num_envs
    course_source = Path("simulation/isaaclab/stair_course.py")
    course_digest = sha256((ROOT / course_source).read_bytes()).hexdigest()
    if args.until_complete:
        if args.resume:
            previous_safe = recorded_manifest.get("gait_rule_id") == SAFE_GAIT_RULE_ID
            if previous_safe != (GAIT_RULE_ID == SAFE_GAIT_RULE_ID):
                parser.error("Resume with the original G1_STAIR_SAFE_FINISH setting; change rules in a fresh --phase-checkpoint run")
            try:
                eval_count = nominal_width(recorded_manifest["continual"], continual_spec, args.resize_on_resume)
            except ValueError as exc:
                parser.error(str(exc))
            previous_digest = recorded_manifest["source_sha256"].get(str(course_source))
            historical = previous_digest == LEGACY_COURSE_SHA256 and GAIT_RULE_ID != SAFE_GAIT_RULE_ID
            if not historical and not compatible_resume_course(previous_digest, course_digest, GAIT_RULE_ID):
                parser.error("The saved run requires its original course and reward contract")
        else:
            (output / "rolling").mkdir()
        lock = (output / ".writer.lock").open("a+b")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            parser.error("Another trainer holds this continual run directory")

    def emit(record):
        append_event(output / "progress.jsonl", record, bounded=args.until_complete)
        if not args.until_complete or "event" not in record or record.get("confirmed"):
            print(json.dumps(json_value(record)), flush=True)

    nominal_courses = initial_batch(eval_count)
    if args.resume:
        wait_for_archive_space(output)
    try:
        milestones = ConditionMilestones(output, interleave=args.interleave_partial_checks) if args.until_complete else None
        robust = RobustFinish(output, emit, args.model) if args.until_complete else None
        if args.resume:
            milestones.backfill_repeated_observations(nominal_courses)
        if args.until_complete:
            gait_config = output / f"{GAIT_RULE_ID}.json"
            gait_record = dict(gait_rule_id=GAIT_RULE_ID, course_source=str(course_source), course_sha256=course_digest)
            if GAIT_RULE_ID == SAFE_GAIT_RULE_ID:
                gait_record["slip_source_sha256"] = file_digest(Path(__file__).with_name("stair_slip.py"))
                gait_record["slip_rule_id"] = RULE_IDS[configured_estimator()]
                gait_record["contact_motion_sha256"] = file_digest(Path(__file__).with_name("stair_contact_motion.py"))
            if gait_config.is_file():
                stored = json.loads(gait_config.read_text())
                if compatible_resume_course(stored.get("course_sha256"), course_digest, GAIT_RULE_ID):
                    stored["course_sha256"] = course_digest
                # Older runs stored the source hash of the legacy monitor before estimator selection
                # existed. Only this exact refactor is compatible, and only in legacy motion mode.
                if (GAIT_RULE_ID == SAFE_GAIT_RULE_ID and configured_estimator() == LEGACY
                        and stored.get("slip_source_sha256") == "ee8143a0719cf160f7bf7f1bee4968de5050450a8bbb0b2ebbab023f28785377"
                        and gait_record["slip_source_sha256"] == "235752ad03298b346721fd518788422ef330d8ab8f693e9e8cdb2c241a0fa6e6"
                        and gait_record["contact_motion_sha256"] == "6b66161939cad7721e22e9d669b1c2c0b05eca321778cd4bc860efa6bc8cc504"
                        and "slip_rule_id" not in stored and "contact_motion_sha256" not in stored):
                    for key in ("slip_source_sha256", "slip_rule_id", "contact_motion_sha256"):
                        stored[key] = gait_record[key]
                if (GAIT_RULE_ID != MATERIAL_GAIT_RULE_ID and configured_estimator() == LEGACY
                        and stored.get("slip_source_sha256") == "9ccfffa727e166993a5a60a7b0fb7d76902a938c42ac5137f5276ec6fea0ff89"
                        and stored.get("slip_rule_id") == RULE_IDS[LEGACY]
                        and gait_record.get("slip_source_sha256") == "235752ad03298b346721fd518788422ef330d8ab8f693e9e8cdb2c241a0fa6e6"):
                    stored["slip_source_sha256"] = gait_record["slip_source_sha256"]
                if stored != gait_record:
                    raise ValueError("The current gait rule differs from this continual run's committed rule")
            if not gait_config.is_file():
                replace_json(gait_config, gait_record)
        if args.resume and (output / f"{GAIT_COMPLETION}.json").is_file():
            try:
                receipt = json.loads((output / f"{GAIT_COMPLETION}.json").read_text())
                primary, required = complete_conditions(receipt["primary"], nominal_courses)
                repeated, _ = complete_conditions(receipt["confirmation"], nominal_courses)
                if primary == required and repeated == required:
                    robust.queue(output / f"{GAIT_COMPLETION}.pt", receipt)
            except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
                emit(dict(event="historical_nominal_verification_invalid", error=str(error)))
        if args.resume and (verified := robust.verified()) is not None:
            _, checkpoint, _ = load_rolling_checkpoint(output)
            check_phase_lineage(checkpoint["progress"], recorded_manifest)
            progress.update(checkpoint["progress"], status="completed", completion_checkpoint=verified["completion_checkpoint"],
                            completion_checkpoint_sha256=verified["checkpoint_sha256"])
            return
        is_phase = phase_parent is not None or bool((recorded_manifest or {}).get("phase_parent"))
        recovery_config = (configure_recovery(output, args.recovery_demos, args.challenger, phase=is_phase)
                           if args.until_complete else {})
        gpu = check_runtime()
        app = AppLauncher(args).app
        import omni.usd
        from simulation.isaaclab.stair_collect import collect_rollout
        from simulation.isaaclab.stair_env import ROBOT_PATH, StairEnv
        from simulation.isaaclab.stair_policy import StairInputs

        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        net = StairMeanPolicy(args.model if official else None).to(args.device)
        original_actor = actor_digest(net.state_dict()) if official else None
        policy = StairInputs(args.model, args.device, net=net)
        critic = make_critic(args.device)
        log_std = nn.Parameter(torch.full((29,), math.log(INITIAL_STD), device=args.device))
        optimizer = torch.optim.Adam([*net.parameters(), *critic.parameters(), log_std], lr=stair_official.INITIAL_LR if official else LEARNING_RATE)
        parent = None
        checkpoint_path = None
        recovery_state = None
        recovery_decision = None
        new_gait_after_resume = False
        rng_state = None
        # Before the first durable save an interrupted official launch has no learned state.
        # Only reconstruct the seeded bootstrap when neither a checkpoint nor an episode ever existed.
        bootstrap_interrupted = (args.resume and official and not any((output / "rolling").glob("checkpoint-*.pt"))
                                 and not (output / "checkpoint-0000.pt").exists()
                                 and not (output / "partial-traces").exists()
                                 and not (output / stair_official.BASELINE).exists())
        if (args.resume and not bootstrap_interrupted) or args.initial_checkpoint is not None or phase_parent is not None:
            if args.resume:
                checkpoint_path, checkpoint, unreadable = load_rolling_checkpoint(output)
                progress = checkpoint["progress"].copy()
                if official and (progress.get("initialization_mode"), progress.get("command_protocol")) != (
                        stair_official.MODE, origin["command_protocol"]):
                    raise ValueError("Rolling official provenance or command protocol differs")
                check_phase_lineage(progress, recorded_manifest)
                if progress.get("material_phase") != material_phase or (material_phase and progress.get("gait_rule_id") != GAIT_RULE_ID):
                    raise ValueError("Checkpoint safety phase differs from this successor")
                saved_rule = progress.get("gait_rule_id", LEGACY_GAIT_RULE_ID)
                new_gait_after_resume = saved_rule != GAIT_RULE_ID
                if new_gait_after_resume:
                    progress.update(prior_gait_rule_id=saved_rule, gait_rule_id=GAIT_RULE_ID)
                recovery_state = checkpoint.get("recovery_state")
                recovery_decision = checkpoint.get("recovery_decision")
                parent = recorded_manifest["initial_checkpoint"]
                previous_width = progress.get("physical_envs", eval_count)
                if previous_width != args.num_envs:
                    if not args.resize_on_resume:
                        raise ValueError("Checkpoint training width changed; enable --resize-on-resume to resize it")
                    emit(dict(event="physical_env_resize", utc=datetime.now(timezone.utc).isoformat(),
                              from_envs=previous_width, to_envs=args.num_envs, nominal_envs=eval_count,
                              checkpoint_path=str(checkpoint_path), checkpoint_sha256=file_digest(checkpoint_path),
                              ppo_updates=progress["ppo_updates"], optimizer_steps=progress["optimizer_steps"],
                              rollout_course_counts=dict(Counter(c.kind for c in initial_batch(args.num_envs)))))
                progress.update(physical_envs=args.num_envs, nominal_eval_envs=eval_count)
            elif phase_parent is not None:
                checkpoint = phase_state
                phase_state = None
                parent = phase_parent
                progress = new_phase_progress(parent, args.num_envs, eval_count)
            else:
                checkpoint_path = args.initial_checkpoint.resolve(strict=True)
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                parent = dict(path=str(checkpoint_path), sha256=sha256(checkpoint_path.read_bytes()).hexdigest(),
                              **checkpoint["progress"])
            net.load_state_dict(checkpoint["mean_policy"], strict=True)
            critic.load_state_dict(checkpoint["critic"], strict=True)
            with torch.no_grad():
                log_std.copy_(checkpoint["log_std"])
            restore_ppo_optimizer(optimizer, checkpoint["optimizer"], net, critic, log_std)
            adaptive_requested |= official and is_adaptive(optimizer)
            rng_state = checkpoint["torch_rng"], checkpoint["cuda_rng"]
            torch.set_rng_state(rng_state[0])
            torch.cuda.set_rng_state(rng_state[1], device=args.device)
            del checkpoint
            if args.resume:
                progress.update(status="resuming")
                replace_json(output / "session.json", progress)
                emit(dict(event="resume", checkpoint=str(checkpoint_path), checkpoint_sha256=file_digest(checkpoint_path),
                          unreadable_checkpoints=unreadable, **progress))
        teacher = None
        if args.approach_teacher or "demos" in recovery_config:
            with torch.random.fork_rng(devices=[torch.device(args.device).index]):
                teacher = StairMeanPolicy(args.model).to(args.device).eval().requires_grad_(False)
        recovery = None
        if "demos" in recovery_config:
            from simulation.isaaclab.stair_recovery import StairRecovery

            recovery = StairRecovery(teacher, Path(recovery_config["demos"]["path"]), args.device)
            recovery.partial_archive = output / "partial-traces"
            if recovery_state is not None:
                recovery.load_state_dict(recovery_state)
        if recovery_config:
            for key in ("recovery_attempts", "recovery_promotions"):
                progress.setdefault(key, 0)
            progress.setdefault("challenger_evaluated", False)
        if args.num_envs == 1:
            courses = initial_batch(20)
            env = StairEnv(courses, policy, USD, args.device)
            axes = env.joints.verify_axes(env.robot, env.sim, omni.usd.get_context().get_stage(), ROBOT_PATH)
        else:
            from simulation.isaaclab.stair_vector_collect import collect_vector_rollout, evaluate_vector_rollout
            from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
            from simulation.isaaclab.stair_vector_env import StairVectorEnv

            if args.live_port is not None:
                from simulation.isaaclab.stair_live import LiveView
                viewer = LiveView(port=args.live_port, run_id=output.parent.name)
                print(f"Live RGB: {viewer.url}", flush=True)
            courses = initial_batch(args.num_envs)
            vector_policy = VectorStairInputs(args.model, args.num_envs, args.device)

            def make_cameras(camera_cfg, count, device):
                if viewer is not None:
                    viewer.attach_camera(device)
                return VectorStairDepth(count, camera_cfg, device)

            env = StairVectorEnv(courses, policy.cfg, USD, args.device, camera_factory=make_cameras)
            axes = env.joints.verify_axes(env.robot, env.sim, omni.usd.get_context().get_stage(), env.robot_prim_path)
        if not args.resume:
            optimizer_settings = dict(learning_rate=optimizer.param_groups[0]["lr"], max_ppo_attempts=PPO_MAX_ATTEMPTS,
                                      ppo_backtrack_factor=PPO_BACKTRACK_FACTOR)
            if adaptive_requested:
                optimizer_settings = adaptive_settings(desired_schedule)
                if desired_schedule == SYMMETRY_MODE:
                    optimizer_settings.update(symmetry_profile=symmetry_profile, symmetry_loss=mirror_settings(symmetry_profile))
            write_json(output / "manifest.json", dict(
                argv=sys.argv, started_utc=datetime.now(timezone.utc).isoformat(), gpu=gpu,
                source_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                source_sha256={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in
                               (*Path(__file__).resolve().parent.glob("stair_*.py"),
                                ROOT / "simulation/policy/training_prep/stair_network.py",
                                ROOT / "simulation/policy/training_prep/ppo_rollout.py")},
                isaac_sim=Path("/isaac-sim/VERSION").read_text().strip(), torch=torch.__version__,
                seed=args.seed, public_weight_initialization=official, official_initialization=origin,
                amp=False, physical_envs=args.num_envs,
                gait_rule_id=GAIT_RULE_ID,
                continual=continual_spec if args.until_complete else None, signal_factors=trial_factors,
                approach_teacher=dict(role="frozen pre-riser labeler for student observations",
                                      model_dir=str(args.model), used_in_evaluation=False) if args.approach_teacher else None,
                recovery=recovery_config or None, phase_parent=phase_parent,
                initial_checkpoint=parent, benchmark=args.benchmark, live_url=viewer.url if viewer else None,
                slot_policy_steps=args.policy_steps_per_slot, courses=[course.metadata() for course in courses],
                live_joint_axes=axes, joints=env.joints.contract(), env_yaml_sha256=continual_spec["env_yaml_sha256"],
                hyperparameters=dict(optimizer_schedule=desired_schedule if adaptive_requested else "legacy",
                                     gamma=ppo_discount(), gae_lambda=.95, clip=CLIP,
                                     epochs=EPOCHS, minibatches=MINIBATCHES, target_kl=TARGET_KL,
                                     **optimizer_settings,
                                     entropy_coefficient=ENTROPY_COEFFICIENT, initial_std=log_std.detach().exp().tolist()),
            ))
        # Sim/renderer initialization may consume RNG. Start the first new rollout
        # and its durable bootstrap checkpoint from the saved policy RNG state.
        if rng_state is not None:
            torch.set_rng_state(rng_state[0])
            torch.cuda.set_rng_state(rng_state[1], device=args.device)
        if not args.resume or bootstrap_interrupted:
            if args.until_complete:
                checkpoint_path = save_rolling_checkpoint(output / "rolling", net, critic, log_std, optimizer,
                                                          progress, recovery=recovery, official_initialization=origin)
                os.link(checkpoint_path, output / "checkpoint-0000.pt")
                sync_directory(output)
                if phase_parent is not None:
                    emit(dict(event="geometry_phase_started", geometry_profile=GEOMETRY_PROFILE,
                              parent=phase_parent, initial_checkpoint_sha256=file_digest(checkpoint_path)))
            else:
                save_checkpoint(output / "checkpoint-0000.pt", net, critic, log_std, optimizer, progress)

        # The first activation is pinned to a saved behavior checkpoint. Later
        # resumes inherit the schedule, including when recovering without the flag.
        approach_schedule = output / "training-approach.json"
        varying_approach = args.vary_training_approach or approach_schedule.is_file()
        if varying_approach:
            spec = dict(schema=1, distribution="uniform_integer_mm", min_x_mm=-200,
                        max_x_mm=200, seed=args.seed, axes=["x"], eval_reset=configured_reset_profile())
            if approach_schedule.is_file():
                if json.loads(approach_schedule.read_text())["spec"] != spec:
                    raise ValueError("The stored training approach schedule differs from this run")
            else:
                replace_json(approach_schedule, dict(spec=spec, activated_after_update=progress["ppo_updates"],
                             checkpoint_sha256=file_digest(checkpoint_path),
                             source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))

        from simulation.isaaclab.stair_random_command import apply_pending_curriculum, load_curriculum, milestone_command_spec
        curriculum = load_curriculum(output, progress, checkpoint_path, file_digest)
        if curriculum:
            if not official or not args.until_complete or args.num_envs < required_width:
                raise ValueError("Stair command curriculum requires the parallel official fine-tuning run")
            progress["training_command_curriculum"] = curriculum
        from simulation.isaaclab.stair_heading_phase import load_heading_phase
        heading_phase = load_heading_phase(output, progress, checkpoint_path, file_digest)
        if heading_mode != HEADING_REWARD_SPEC["mode"] and not heading_phase:
            raise ValueError("The heading profile requires an activated heading reward phase")
        if exposure != "off" and (not curriculum or curriculum["mode"] != "random-speed-entry-v5"):
            raise ValueError("Straight exposure requires the v5 recovery curriculum")
        if heading_phase is not None:
            from simulation.isaaclab.stair_random_command import heading_curriculum_supported
            if not curriculum or not heading_curriculum_supported(curriculum["mode"]):
                raise ValueError("Heading reward requires the straight random-speed entry course")
            progress["training_heading_reward"] = heading_phase

        def trace_for(label, seed, mode, checkpoint_path, checkpoint_sha256):
            from simulation.isaaclab.stair_vector_trace import VectorStairTrace

            trace = VectorStairTrace(output / "partial-traces", run_id=f"{output.parent.name}/{label}",
                                     seed=seed, policy_mode=mode)
            trace.checkpoint_sha256 = checkpoint_sha256
            trace.checkpoint_path = str(pin_trace_checkpoint(output, checkpoint_path, checkpoint_sha256))
            return trace

        def evaluate(weights, *, label, checkpoint_path, checkpoint_sha256, policy_mode="student_mean",
                     count=None, command_experiment=None):
            width = eval_count if count is None else count
            if viewer is not None:
                viewer.update_status(ppo_updates=progress["ppo_updates"], physical_envs=args.num_envs,
                                     state="evaluating" if weights is net else "evaluating_candidate")
            if width != args.num_envs:
                from simulation.isaaclab.stair_width_evaluation import isolated_rollout

                return isolated_rollout(output, args.model, label, args.seed, policy_mode, width,
                                        checkpoint_path, checkpoint_sha256, command_experiment=command_experiment)
            trace = trace_for(label, args.seed, policy_mode, checkpoint_path, checkpoint_sha256)
            reports, metadata = evaluate_vector_rollout(env, courses, weights, vector_policy, viewer=viewer, trace=trace,
                                                        command_experiment=command_experiment)
            metadata.update(run_id=f"{output.parent.name}/{label}", physical_envs=width,
                            partial_trace_index=str(output / "partial-traces/best.json"))
            return reports, metadata

        def repeat_milestone(receipt, checkpoint):
            record = json.loads(receipt.read_text())
            digest = record["checkpoint_sha256"]
            pinned = receipt.with_name("behavior.pt")
            if file_digest(pinned) != digest:
                raise RuntimeError(f"Unable to repeat a damaged behavior checkpoint: {pinned}")
            width = observed_width(record, eval_count)
            repeat_courses = courses if width == args.num_envs else initial_batch(width)
            actor, value, deviation = net, critic, log_std
            if width == args.num_envs and file_digest(checkpoint) != digest:
                payload = torch.load(pinned, map_location="cpu", weights_only=True)
                actor, value = deepcopy(net), deepcopy(critic)
                actor.load_state_dict(payload["mean_policy"], strict=True)
                value.load_state_dict(payload["critic"], strict=True)
                deviation = payload["log_std"].to(args.device)
            label = f'{record["mode"]}-{record["run"]}-{digest[:12]}-confirmation'
            repeated_command = milestone_command_spec((record.get("metadata") or {}).get("command_experiment"), width)
            if record["mode"] == "deterministic":
                reports, metadata = evaluate(actor, label=label, checkpoint_path=pinned, checkpoint_sha256=digest,
                                             count=width, command_experiment=repeated_command)
            else:
                if viewer is not None:
                    viewer.update_status(state="confirming_sampled_progress", ppo_updates=progress["ppo_updates"])
                repeat_seed = int(sha256(label.encode()).hexdigest()[:15], 16)
                reset_deltas = record["metadata"].get("reset_deltas")
                repeat_heading = record["metadata"].get("heading_profile", record["metadata"].get("heading_penalty_enabled", False))
                if width != args.num_envs:
                    from simulation.isaaclab.stair_width_evaluation import isolated_rollout

                    reports, metadata = isolated_rollout(output, args.model, label, repeat_seed,
                                                         "ppo_sample", width, pinned, digest, reset_deltas=reset_deltas,
                                                         command_experiment=repeated_command, heading_penalty=repeat_heading)
                else:
                    with torch.random.fork_rng(devices=[torch.device(args.device).index]):
                        torch.manual_seed(repeat_seed)
                        _, reports, metadata = collect_vector_rollout(
                            env, courses, None, value, deviation, actor, vector_policy, viewer=viewer, reset_deltas=reset_deltas,
                            command_experiment=repeated_command, heading_penalty=repeat_heading,
                            trace=trace_for(label, repeat_seed, "ppo_sample", pinned, digest),
                        )
                metadata.update(seed=repeat_seed, physical_envs=width, run_id=f"{output.parent.name}/{label}",
                                partial_trace_index=str(output / "partial-traces/best.json"))
            covered, required = complete_conditions(reports, repeat_courses)
            full_candidate = None
            if record["mode"] == "deterministic" and covered == required and "observed_witnesses" in record:
                primary = witness_reports(record["observed_witnesses"])
                prior_covered, _ = complete_conditions(primary, repeat_courses)
                if prior_covered == required:
                    payload = torch.load(pinned, map_location="cpu", weights_only=True)
                    result = dict(event="deterministic_evaluation", ppo_updates=payload["progress"]["ppo_updates"],
                                  checkpoint_sha256=digest, gait_rule_id=GAIT_RULE_ID, student_only=True,
                                  primary=primary, primary_metadata=record["metadata"], confirmation=reports,
                                  confirmation_metadata=metadata, confirmed=True, covered=sorted(required),
                                  required=sorted(required), confirmation_scope="nominal_two_resets", robust_verified=False)
                    preserve_milestone(output, pinned, GAIT_COMPLETION, result)
                    replace_json(output / "latest-evaluation.json", result)
                    robust.queue(pinned, result)
                    emit(result)
                elif args.interleave_partial_checks:
                    # The independent check itself found a complete nominal run.
                    # Preserve it even when per-condition high-water marks already
                    # existed separately from prior runs of this or another policy.
                    full_candidate = milestones.observe(pinned, reports, gait_rule_id=GAIT_RULE_ID,
                        mode="deterministic", run=record["run"] + "-full-nominal",
                        metadata=metadata, digest=digest, full_nominal=True)
            additional = milestones.confirm(receipt, reports, metadata)
            if full_candidate is not None and not full_candidate.with_name("confirmation.json").is_file():
                repeat_milestone(full_candidate, checkpoint)
            return additional

        def evaluate_curriculum(checkpoint):
            from simulation.isaaclab.stair_first_contact import analyze
            index = progress["ppo_updates"]
            digest = file_digest(checkpoint)
            root = output / "curriculum-evaluations"
            if curriculum.get("previous"):
                root = root / curriculum["mode"]
            record = root / f"{index:08d}-{digest}.json"
            if record.exists():
                return
            record.parent.mkdir(parents=True, exist_ok=True)
            spec = dict(mode=curriculum["mode"], seed=args.seed, rollout=0)
            # A separate native evaluator can finish the next phase's baseline while the
            # preceding phase evaluates its child. Accept only its sealed, matched 75 lanes.
            prepared = output / "prepared-curriculum-panels" / spec["mode"] / digest / "verified.json"
            if prepared.is_file():
                evidence = json.loads(prepared.read_text())
                receipt_path = Path(evidence["receipt"])
                manifest = json.loads(receipt_path.read_text())
                if (evidence["checkpoint_sha256"] != digest or evidence["update"] != index
                        or evidence["optimizer_steps"] != 0 or file_digest(receipt_path) != evidence["receipt_sha256"]
                        or manifest["checkpoint_sha256"] != digest or manifest["policy_mode"] != "student_mean"
                        or manifest["status"] != "recorded" or manifest["seed"] != spec["seed"]
                        or evidence["dataset_sha256"] != manifest["dataset"]["sha256"]
                        or any(lane["course_geometry"].get("command_experiment") != spec for lane in manifest["lanes"])):
                    raise ValueError("Independent curriculum baseline does not match the active evaluation")
                reports = manifest["lanes"]
                raw = dict(receipt_path=str(receipt_path), receipt_sha256=evidence["receipt_sha256"],
                           dataset_sha256=evidence["dataset_sha256"])
            else:
                reports, meta = evaluate(net, label=f"{curriculum['mode']}-{index:08d}-{digest[:12]}",
                                         checkpoint_path=checkpoint, checkpoint_sha256=digest, command_experiment=spec)
                raw = meta["episode_archive"]
                receipt_path = Path(meta["partial_trace_index"]).parent / raw["receipt_path"]
            complete_conditions(reports, nominal_courses)
            contacts = analyze(receipt_path)
            cells = [dict(course=r["course"], rise_m=r["rise_m"], going_m=r["going_m"], outcome=r["outcome"],
                          first_stable=(not contact["first_stair_contact_later_treads_only"]
                                        and r["support"]["descent_levels" if r["course"] == "down" else "ascent_levels"] >= 1),
                          reward=r["reward"], **contact)
                     for r, contact in zip(reports, contacts, strict=True)]
            replace_json(record, dict(ppo_updates=index, checkpoint_sha256=digest, command_experiment=spec,
                         trials=len(cells), safe_completions=sum(r["outcome"] == "complete" for r in cells),
                         reached=sum(r["first_stair_contact_observed"] for r in cells),
                         first_collisions=sum(r["collision_on_first_stair_contact"] for r in cells),
                         terminal_causes=dict(Counter(r["outcome"] for r in cells)), cells=cells, raw=raw))

        successor = (recorded_manifest or {}).get("command_successor")

        def evaluate_if_due(checkpoint, *, force=False):
            from simulation.isaaclab.stair_command_successor import due_evaluations
            index = progress["ppo_updates"]
            diagnostic, nominal_due = due_evaluations(index, args.eval_every, curriculum=curriculum,
                                                      material=material_phase, successor=successor, force=force)
            if diagnostic:
                evaluate_curriculum(checkpoint)
            if not args.until_complete or not nominal_due:
                return checkpoint

            def evaluate_student(phase):
                digest = file_digest(checkpoint)
                return evaluate(net, label=f"update-{index:08d}-{digest[:12]}-{phase}", checkpoint_path=checkpoint,
                                checkpoint_sha256=digest)

            nominal = run_periodic_evaluation(
                output, checkpoint, progress, evaluate_student, nominal_courses, emit, milestones,
                interleave=args.interleave_partial_checks,
            )
            if nominal:
                robust.queue(checkpoint, json.loads((output / "latest-evaluation.json").read_text()))
            staged = "challenger" in recovery_config and not progress.get("challenger_evaluated", False)
            already_compared = ((progress.get("last_recovery_update"), progress.get("last_recovery_gait_rule_id"))
                                == (index, GAIT_RULE_ID))
            if nominal or already_compared or (not staged and recovery is None):
                return checkpoint
            baseline = json.loads((output / "latest-evaluation.json").read_text())
            if staged:
                source = recovery_config["challenger"]
                path = Path(source["path"])
                if sha256(path.read_bytes()).hexdigest() != source["sha256"]:
                    raise ValueError("The challenger checkpoint changed after configuration")
                payload = torch.load(path, map_location="cpu", weights_only=True)
                candidate = deepcopy(net)
                candidate.load_state_dict(payload["mean_policy"], strict=True)
                del payload
                metrics = dict(source=source, status="candidate")
                kind = "challenger"
            else:
                candidate, metrics = recovery.candidate(net)
                kind = "stair_recovery"
            report = dict(event="recovery_decision", proposal=kind, ppo_updates=index,
                          gait_rule_id=GAIT_RULE_ID,
                          baseline_checkpoint_sha256=baseline["checkpoint_sha256"], training_metrics=metrics,
                          accepted=False, reason="no_candidate")
            chosen = baseline
            next_progress = dict(progress, last_recovery_update=index,
                                 last_recovery_gait_rule_id=GAIT_RULE_ID,
                                 recovery_attempts=progress["recovery_attempts"] + 1,
                                 checkpoint_sequence=progress["checkpoint_sequence"] + 1)
            if staged:
                next_progress["challenger_evaluated"] = True
            if candidate is not None:
                if not all(parameter.isfinite().all() for parameter in candidate.parameters()):
                    raise ValueError("Nonfinite recovery candidate weights")
                if staged:
                    proposal, proposal_sha = path, source["sha256"]
                else:
                    proposal_folder = output / "recovery-proposals"
                    proposal_folder.mkdir(exist_ok=True)
                    fingerprint = actor_digest(candidate.state_dict())
                    proposal = proposal_folder / f"{baseline['checkpoint_sha256']}-{fingerprint}.pt"
                    if not proposal.is_file():
                        atomic_write(proposal, lambda stream: torch.save(dict(mean_policy=candidate.state_dict(),
                                     proposal=kind, parent_checkpoint_sha256=baseline["checkpoint_sha256"]), stream))
                    proposal_sha = file_digest(proposal)
                stages = count(1)

                def evaluate_challenger(weights):
                    stage = next(stages)
                    mode = "challenger_mean" if staged else "recovery_candidate_mean"
                    return evaluate(weights, label=f"{kind}-{index:08d}-{proposal_sha[:12]}-pass-{stage:03d}",
                                    checkpoint_path=proposal, checkpoint_sha256=proposal_sha, policy_mode=mode)

                report.update(proposal_checkpoint_sha256=proposal_sha, proposal_checkpoint=str(proposal))
                comparison, promoted = compare_recovery_candidate(baseline, candidate, evaluate_challenger, nominal_courses)
                report.update(comparison)
                if promoted is not None:
                    report.update(promote_student(net, candidate, optimizer))
                    chosen = promoted
                    next_progress["recovery_promotions"] += 1
                del candidate
            decision = dict(report=report, evaluation=chosen)
            checkpoint = save_rolling_checkpoint(output / "rolling", net, critic, log_std, optimizer,
                                                 next_progress, recovery=recovery, decision=decision)
            progress.update(next_progress)
            publish_recovery_decision(output, checkpoint, decision)
            emit({key: report[key] for key in ("event", "proposal", "ppo_updates", "accepted", "reason", "gait_rule_id")}
                 | {key: report[key] for key in ("baseline", "trial", "corroborated") if key in report})
            replace_json(output / "session.json", progress)
            if report["accepted"]:
                nominal = run_periodic_evaluation(output, checkpoint, progress, evaluate_student, nominal_courses, emit,
                                                  milestones, interleave=args.interleave_partial_checks)
                if nominal:
                    robust.queue(checkpoint, json.loads((output / "latest-evaluation.json").read_text()))
            return checkpoint

        def official_boundary(checkpoint):
            index = progress["ppo_updates"]
            for prior in range(min(index, 2)):
                if material_phase:
                    stair_official.verify_prior_boundary(output / "initialization-evidence", prior, eval_count,
                                                         expected_gait=LEGACY_SAFE_GAIT_RULE_ID)
                else:
                    stair_official.verify_prior_boundary(output, prior, eval_count)
            if index > 1:
                return
            live_digest = actor_digest(net.state_dict())
            pinned, saved = stair_official.pin_boundary(output, checkpoint, index, live_digest, sync_directory)
            if index == 0:
                stair_official.validate_zero(saved, original_actor, INITIAL_STD)
                stair_official.write_bootstrap_provenance(pinned, saved, args.model, origin, args.seed, INITIAL_STD,
                                                         make_critic, replace_json)
            progress["status"] = "evaluating_official_baseline" if index == 0 else "evaluating_official_candidate"
            replace_json(output / "session.json", progress)
            evaluate_if_due(pinned, force=True)
            stair_official.seal_boundary(output, pinned, index, live_digest, eval_count, replace_json)

        def finish_verified():
            result = robust.verified() if args.until_complete else None
            if result is None:
                return False
            progress.update(status="completed", completion_checkpoint=result["completion_checkpoint"],
                            completion_checkpoint_sha256=result["checkpoint_sha256"])
            return True

        if official:
            official_boundary(checkpoint_path)
        if adaptive_requested and optimizer.param_groups[0].get("schedule") != desired_schedule:
            parent_sha = file_digest(checkpoint_path)
            if args.optimizer_parent_sha256 and parent_sha != args.optimizer_parent_sha256:
                raise ValueError("Durable checkpoint advanced before requested optimizer migration")
            prior_schedule = optimizer.param_groups[0].get("schedule", "legacy")
            split_official_optimizer(optimizer, net, critic, log_std, fresh=progress["ppo_updates"] == 0,
                                     mode=desired_schedule, symmetry_profile=symmetry_profile)
            if prior_schedule in (PREVIOUS_SPLIT_MODE, OFFICIAL_OPTIMIZER):
                ancestry = {key: progress.get(key) for key in (
                    "optimizer_schedule", "optimizer_previous_schedule", "optimizer_parent_sha256",
                    "optimizer_parent_update", "optimizer_warmup_total")}
                if "optimizer_prior_migration" in progress:
                    ancestry["optimizer_prior_migration"] = progress["optimizer_prior_migration"]
                progress["optimizer_prior_migration"] = ancestry
            progress.update(optimizer_previous_schedule=prior_schedule, optimizer_warmup_total=optimizer.param_groups[0]["warmup_total"],
                            optimizer_parent_sha256=parent_sha, optimizer_parent_update=progress["ppo_updates"],
                            optimizer_schedule=desired_schedule)
            if desired_schedule == SYMMETRY_MODE:
                progress["symmetry_profile"] = symmetry_profile
            emit(dict(event="official_optimizer_activated", schedule=desired_schedule, settings=adaptive_settings(desired_schedule),
                      parent_ppo_updates=progress["ppo_updates"], parent_sha256=parent_sha,
                      previous_schedule=prior_schedule, policy_lr=optimizer.param_groups[0]["lr"],
                      critic_lr=optimizer.param_groups[1]["lr"], log_std_lr=optimizer.param_groups[2]["lr"],
                      warmup_rollouts_remaining=optimizer.param_groups[0]["warmup_remaining"]))
        elif args.optimizer_parent_sha256 and progress.get("optimizer_parent_sha256") != args.optimizer_parent_sha256:
            raise ValueError("Adaptive checkpoint descends from a different optimizer migration")
        if desired_schedule == SYMMETRY_MODE and optimizer.param_groups[0].get("symmetry_profile") != symmetry_profile:
            raise ValueError("Checkpoint symmetry profile differs from manifest")
        if args.resume:
            if (recovery_decision is not None
                    and recovery_decision["evaluation"].get("gait_rule_id") == GAIT_RULE_ID):
                publish_recovery_decision(output, checkpoint_path, recovery_decision)
            service_partial_checks(milestones, checkpoint_path, repeat_milestone,
                                   interleave=args.interleave_partial_checks, event="resume")
            if finish_verified():
                return
        if (args.resume or phase_parent is not None) and not (official and progress["ppo_updates"] <= 1):
            # A migrated policy gets a fresh nominal baseline even between normal
            # evaluation boundaries. A restart can finish the same baseline.
            is_phase_baseline = (progress.get("phase_start_ppo_updates") == progress["ppo_updates"]
                                 or (material_phase and material_phase["parent_update"] == progress["ppo_updates"]))
            if is_phase_baseline:
                progress["status"] = "evaluating_phase_baseline"
                replace_json(output / "session.json", progress)
            checkpoint_path = evaluate_if_due(checkpoint_path, force=new_gait_after_resume or is_phase_baseline)
        progress["status"] = "collecting"
        if args.until_complete:
            replace_json(output / "session.json", progress)
        emit(progress)
        indices = (count(progress["rollouts_attempted"] + 1) if args.until_complete
                   else range(1, (args.updates or 20) + 1))
        for index in indices:
            if args.comparison_stop_update is not None and progress["ppo_updates"] >= args.comparison_stop_update:
                progress["status"] = "comparison_budget_reached"
                return
            start = perf_counter()
            if finish_verified():
                break
            if curriculum:
                selected = apply_pending_curriculum(output, progress, checkpoint_path, curriculum, file_digest, replace_json)
                if selected != curriculum:
                    curriculum = selected
                    progress["training_command_curriculum"] = selected
                    emit(dict(event="changed_training_commands", curriculum=selected))
                    evaluate_curriculum(checkpoint_path)
            folder = output / f"rollout-{index:04d}"
            if args.until_complete:
                progress["rollouts_attempted"] = index
                if official:
                    progress["status"] = "collecting"
                    replace_json(output / "session.json", progress)
            else:
                folder.mkdir()

            def record_slot(report):
                slot = report["slot"]
                if not args.until_complete:
                    write_json(folder / f"slot-{slot:02d}.json", report)
                event = {key: report[key] for key in ("slot", "course", "rise_m", "going_m", "policy_steps", "forward_command_steps")}
                event["outcome"] = report["terminal_cause"] or "collector_cut"
                event.update(rollout=index, event="slot_complete", gait_rule_id=GAIT_RULE_ID)
                emit(event)

            if viewer is not None:
                viewer.update_status(rollout=index, ppo_updates=progress["ppo_updates"],
                                     physical_envs=args.num_envs, state="collecting")
            metadata = {}
            train_command = dict(mode=curriculum["mode"], seed=args.seed, rollout=index) if curriculum else None
            if exposure != "off":
                train_command["straight_exposure"] = exposure
            if args.num_envs == 1:
                batch, slots = collect_rollout(env, courses, args.policy_steps_per_slot, critic, log_std,
                                               on_slot=record_slot)
            else:
                label = f"rollout-{index:08d}-primary"
                behavior_digest = file_digest(checkpoint_path) if args.until_complete else None
                batch, slots, metadata = collect_vector_rollout(
                    env, courses, args.policy_steps_per_slot, critic, log_std, net, vector_policy,
                    viewer=viewer, on_slot=record_slot, command_experiment=train_command,
                    heading_penalty=heading_mode if heading_phase else False, training_identity=(args.seed, index),
                    domain_identity=(args.seed, index) if dr != "off" else None,
                    reset_deltas=sample_approach_offsets(args.seed, index, len(courses)) if varying_approach else None,
                    trace=trace_for(label, args.seed, "ppo_sample", checkpoint_path, behavior_digest) if args.until_complete else None,
                )
            collection_time = perf_counter() - start
            speed = dict(physical_envs=args.num_envs, collection_wall_s=collection_time,
                         transitions_per_second=len(batch["reward"]) / collection_time, **metadata)
            if args.benchmark:
                result = dict(progress, event="benchmark", rollout=index, collected=len(batch["reward"]),
                              episode_outcomes=Counter(slot["outcome"] for slot in slots), **speed)
                append_event(output / "progress.jsonl", result)
                print(json.dumps(result), flush=True)
                continue
            if args.until_complete:
                complete_conditions(slots, courses)
                receipt = milestones.observe(
                    checkpoint_path, slots, gait_rule_id=GAIT_RULE_ID, mode="sampled", run=f"rollout-{index:08d}",
                    metadata=dict(ppo_updates=progress["ppo_updates"], rollout=index, physical_envs=len(courses),
                                  policy="raw Gaussian behavior", rng="checkpoint torch_rng and cuda_rng",
                                  reset_profile=configured_reset_profile(), reset_deltas=metadata.get("reset_deltas"),
                                  command_experiment=train_command,
                                  **({"training_domain": {"profile": dr, "seed": args.seed, "rollout": index},
                                      "domain_evaluation": "nominal"} if dr != "off" else {}),
                                  heading_penalty_enabled=heading_phase is not None,
                                  **({"heading_profile": heading_mode} if heading_phase else {}),
                                  run_id=f"{output.parent.name}/{label}",
                                  partial_trace_index=str(output / "partial-traces/best.json"),
                                  partial_traces=metadata.get("partial_traces", [])), digest=behavior_digest,
                    retry_unconfirmed=index % args.eval_every == 0,
                )
            # Inference buffers must become ordinary tensors before the autograd pass.
            batch = {key: tensor.clone() if torch.is_inference(tensor) else tensor for key, tensor in batch.items()}
            samples = {key: tensor.detach().cpu().numpy() for key, tensor in batch.items()}
            if heading_phase is not None and progress["ppo_updates"] == heading_phase["parent_update"]:
                # Preserve the first paired update's minibatch RNG after action sampling.
                samples["ppo_cuda_rng"] = torch.cuda.get_rng_state(args.device).numpy()
            if args.until_complete:
                rolling = output / "rolling"
                estimated = sum(value.nbytes for value in samples.values()) + 64 * 1024 * 1024
                if shutil.disk_usage(rolling).free < estimated:
                    raise OSError(f"Insufficient space for an atomic rollout and checkpoint; need {estimated} bytes free")
                atomic_write(rolling / "samples.npz",
                             lambda stream: np.savez_compressed(stream, rollout_index=index, **samples))
                replace_json(rolling / "slots.json", dict(rollout=index, slots=slots))
            else:
                with (folder / "samples.npz").open("xb") as stream:
                    np.savez_compressed(stream, **samples)
            del samples
            try:
                stats = ppo_update(net, critic, log_std, optimizer, batch, teacher=teacher if args.approach_teacher else None)
            except PPOUpdateRejected as exc:
                if not args.until_complete:
                    raise
                progress.update(rollout_retries=progress["rollout_retries"] + 1,
                                checkpoint_sequence=progress["checkpoint_sequence"] + 1)
                checkpoint_path = save_rolling_checkpoint(output / "rolling", net, critic, log_std, optimizer,
                                                          progress, recovery=recovery)
                emit(dict(event="ppo_rollout_retry", reason=str(exc), **progress))
                replace_json(output / "session.json", progress)
                service_partial_checks(milestones, checkpoint_path, repeat_milestone,
                                       interleave=args.interleave_partial_checks, event="ppo_retry", receipt=receipt)
                continue
            steps_this_update = stats.pop("optimizer_steps")
            if recovery is not None:
                recovery.observe(batch, source=rolling / "samples.npz")
            progress.update(
                status="training", ppo_updates=progress["ppo_updates"] + 1,
                optimizer_steps=progress["optimizer_steps"] + steps_this_update,
                transitions=progress["transitions"] + len(batch["reward"]),
            )
            if current_layout(optimizer):
                progress["optimizer_last_update"] = {key:stats[key] for key in (
                    "optimizer_schedule", "critic_only", "warmup_rollouts_remaining", "critic_lr",
                    "learning_rate", "next_learning_rate", "accepted_log_std_lr", "next_log_std_lr",
                    "min_action_std", "max_action_std", "mean_shift_kl", "mean_only_kl", "scale_only_kl",
                    "mean_std_before", "mean_std_after", "max_log_std_change", "proposed_log_std_lr",
                    "post_update_exact_kl", "rejected_ppo_candidates")}
                if desired_schedule == SYMMETRY_MODE:
                    progress["optimizer_last_update"].update({k: stats[k] for k in (
                        "symmetry_profile", "symmetry_evaluated_rows", "symmetry_coefficient",
                        "symmetry_normalized_mse", "symmetry_raw_mse")})
            result = dict(progress, **stats, **speed, event="ppo_update", elapsed_wall_s=perf_counter() - start,
                          optimizer_steps_this_update=steps_this_update,
                          episode_outcomes=Counter(slot["terminal_cause"] or "collector_cut" for slot in slots),
                          mean_slot_return=float(batch["reward"].sum()) / len(slots))
            if args.until_complete:
                progress["checkpoint_sequence"] += 1
                result["checkpoint_sequence"] = progress["checkpoint_sequence"]
                checkpoint_path = save_rolling_checkpoint(output / "rolling", net, critic, log_std, optimizer,
                                                          progress, recovery=recovery)
                replace_json(output / "session.json", progress)
            else:
                save_checkpoint(output / f"checkpoint-{index:04d}.pt", net, critic, log_std, optimizer, progress)
            emit(result)
            # Sampled milestones hold a hard link to their exact behavior weights.
            # Persist the optimizer step before potentially long physics confirmations.
            # On restart milestones.pending() picks up an interrupted confirmation.
            if official and progress["ppo_updates"] == 1:
                official_boundary(checkpoint_path)
            if args.until_complete:
                service_partial_checks(milestones, checkpoint_path, repeat_milestone,
                                       interleave=args.interleave_partial_checks, event="ppo_update", receipt=receipt)
            checkpoint_path = evaluate_if_due(checkpoint_path)
        progress["status"] = "completed"
    except KeyboardInterrupt:
        progress["status"] = "interrupted"
        print(json.dumps(progress), flush=True)
    except Exception as exc:
        progress.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(json.dumps(progress), flush=True)
        raise
    finally:
        if args.until_complete:
            replace_json(output / "session.json", progress)
        else:
            write_json(output / "session.json", progress)
        if viewer is not None:
            viewer.close()
        if app is not None:
            app.close(wait_for_replicator=False, skip_cleanup=True)
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    if "--stable-step" in sys.argv:
        from simulation.isaaclab.stair_stable_train import main as stable_main
        stable_main()
    else:
        main()
