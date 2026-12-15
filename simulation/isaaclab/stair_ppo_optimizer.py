"""Checkpoint-compatible Adam groups for direct fine-tuning of the released Stair policy."""
import math

import torch

PREVIOUS_MODE = "official-split-adaptive-v1"
PREVIOUS_SPLIT_MODE = "official-split-adaptive-v2"
MODE = "official-split-adaptive-v3"
SYMMETRY_MODE = "official-split-adaptive-v4"
ADAPTIVE_MODES = (PREVIOUS_MODE, PREVIOUS_SPLIT_MODE, MODE, SYMMETRY_MODE)
POLICY_LR = 1e-5
POLICY_LR_MAX = 3e-5
POLICY_LR_MIN = 1e-8
CRITIC_LR = 3e-4
CRITIC_LR_MAX = 1e-2
PREVIOUS_SCALE_LR = 1e-3
SCALE_LR = 3e-4
SYMMETRY_SCALE_LR = 2.5e-4
SYMMETRY_LOG_STD_CHANGE = .005
SCALE_LR_MIN = 1e-8
MAX_LOG_STD_CHANGE = .006
STD_MIN, STD_MAX = .03, .25
WARMUP_ROLLOUTS = 5
MIGRATION_WARMUP = 3
MINIBATCH_KL_FACTOR = 2.5
BACKTRACK = .5


def max_halvings(rate, floor):
    return max(0, math.ceil(math.log2(rate / floor)))


def limits_for(mode):
    if mode not in (MODE, SYMMETRY_MODE):
        raise ValueError(f"Unknown joint adaptive schedule {mode!r}")
    return (SYMMETRY_SCALE_LR, SYMMETRY_LOG_STD_CHANGE) if mode == SYMMETRY_MODE else (SCALE_LR, MAX_LOG_STD_CHANGE)


def adaptive_settings(mode=MODE):
    scale_lr, max_log_std = limits_for(mode)
    return dict(learning_rate=POLICY_LR, initial_critic_learning_rate=CRITIC_LR,
                critic_learning_rate_max=CRITIC_LR_MAX, log_std_learning_rate=scale_lr,
                log_std_rate_min=SCALE_LR_MIN, log_std_rate_max=scale_lr,
                max_rollout_log_std_change=max_log_std,
                policy_rate_min=POLICY_LR_MIN, policy_rate_max=POLICY_LR_MAX,
                standard_deviation_limits=[STD_MIN, STD_MAX], minibatch_kl_factor=MINIBATCH_KL_FACTOR,
                fresh_critic_only_rollouts=WARMUP_ROLLOUTS, migration_critic_only_rollouts=MIGRATION_WARMUP,
                ppo_backtrack_factor=BACKTRACK,
                max_ppo_attempts=1 + max_halvings(POLICY_LR_MAX, POLICY_LR_MIN) + max_halvings(scale_lr, SCALE_LR_MIN))


def is_adaptive(optimizer):
    return optimizer.param_groups[0].get("schedule") in ADAPTIVE_MODES


def current_layout(optimizer):
    return optimizer.param_groups[0].get("schedule") in (MODE, SYMMETRY_MODE)


@torch.no_grad()
def bound_log_std(log_std, rollout_start=None, max_change=MAX_LOG_STD_CHANGE):
    if not torch.isfinite(log_std).all().item():
        raise ValueError("Nonfinite PPO exploration log_std")
    if rollout_start is not None:
        log_std.clamp_(rollout_start - max_change, rollout_start + max_change)
    log_std.clamp_(math.log(STD_MIN), math.log(STD_MAX))


@torch.no_grad()
def gaussian_shift(old_mean, new_mean, old_log_std, new_log_std):
    """KL(old || new), summed over actions and averaged over observations."""
    old_log_std, new_log_std = old_log_std.double(), new_log_std.double()
    log_ratio = 2 * (old_log_std - new_log_std)
    # expm1 avoids cancellation when a scale barely changes.
    scale = (.5 * (log_ratio.expm1() - log_ratio)).sum()
    squared_delta = (new_mean - old_mean).double().square().mean(0)
    mean_shift = (.5 * squared_delta * (-2 * new_log_std).exp()).sum()
    pure_mean = (.5 * squared_delta * (-2 * old_log_std).exp()).sum()
    result = dict(mean_shift_kl=mean_shift.item(), scale_only_kl=scale.item(), mean_only_kl=pure_mean.item(),
                  mean_std_before=old_log_std.exp().mean().item(), mean_std_after=new_log_std.exp().mean().item(),
                  max_log_std_change=(new_log_std-old_log_std).abs().max().item())
    return {key: value if math.isfinite(value) else None for key, value in result.items()}


def rejected_groups(shift):
    """Backtrack the dominant term, or both groups when both contribute materially."""
    mean, scale = shift["mean_shift_kl"], shift["scale_only_kl"]
    if mean is None or scale is None or mean + scale <= 0:
        return ["actor_encoder", "log_std"]
    # On the sampled minibatch the rejection threshold is noisy. Use the exact
    # Gaussian shift on those same observations for attribution, including all 29 actions.
    return [role for role, term in (("actor_encoder", mean), ("log_std", scale)) if term >= .2 * (mean + scale)]


def parameter_layout(groups, net, critic, log_std):
    """Map serialized role order to live parameters, including the original unsplit Adam."""
    actor, value = list(net.parameters()), list(critic.parameters())
    if len(groups) == 1 and not groups[0].get("schedule"):
        if not math.isfinite(groups[0]["lr"]) or groups[0]["lr"] <= 0:
            raise ValueError("Invalid legacy Adam learning rate")
        return [[*actor, *value, log_std]]
    policy = groups[0]
    roles = [g.get("role") for g in groups]
    remaining = policy.get("warmup_remaining")
    total = policy.get("configured_warmup_updates", WARMUP_ROLLOUTS)
    if (type(total) is not int or total < 0 or type(remaining) is not int or not 0 <= remaining <= total
            or not POLICY_LR_MIN <= policy["lr"] <= POLICY_LR_MAX or len(groups) < 2
            or not 0 < groups[1]["lr"] <= CRITIC_LR_MAX):
        raise ValueError("Invalid adaptive PPO learning rate or warm-up countdown")
    mode = policy.get("schedule")
    if mode == PREVIOUS_MODE and roles == ["actor_encoder_scale", "critic"]:
        return [[*actor, log_std], value]
    allowed_totals = (total,) if "configured_warmup_updates" in policy else (MIGRATION_WARMUP, WARMUP_ROLLOUTS)
    if (mode in (PREVIOUS_SPLIT_MODE, MODE, SYMMETRY_MODE) and roles == ["actor_encoder", "critic", "log_std"]
            and policy.get("warmup_total") in allowed_totals
            and remaining <= policy["warmup_total"]):
        rate = groups[2]["lr"]
        valid_rate = (0 < rate <= PREVIOUS_SCALE_LR if mode == PREVIOUS_SPLIT_MODE
                      else SCALE_LR_MIN <= rate <= limits_for(mode)[0])
        if mode == SYMMETRY_MODE and policy.get("symmetry_profile") not in ("off", "mirror-v1"):
            raise ValueError("Missing or invalid durable symmetry profile")
        if valid_rate:
            return [actor, value, [log_std]]
    raise ValueError("Unrecognized adaptive PPO checkpoint layout")


def split_official_optimizer(optimizer, net, critic, log_std, *, fresh, mode=MODE, symmetry_profile="off", warmup_updates=None):
    """Activate the current schedule once, retaining all existing Adam tensors."""
    scale_cap, _ = limits_for(mode)
    if symmetry_profile not in ("off", "mirror-v1") or symmetry_profile != "off" and mode != SYMMETRY_MODE:
        raise ValueError("Invalid run symmetry profile for the optimizer")
    groups = optimizer.param_groups
    expected = parameter_layout(groups, net, critic, log_std)
    if any(list(map(id, g["params"])) != list(map(id, seq)) for g, seq in zip(groups, expected, strict=True)):
        raise ValueError("Unexpected live PPO parameter order")
    bound_log_std(log_std)
    stored = groups[0].get("schedule")
    if warmup_updates is not None and (type(warmup_updates) is not int or warmup_updates < 0 or not fresh):
        raise ValueError("Configure the critic-only duration at the start of a new run")
    if stored == mode:
        if groups[0].get("symmetry_profile", "off") != symmetry_profile:
            raise ValueError("Cannot change a checkpoint's symmetry profile in place")
        return
    if stored == SYMMETRY_MODE:
        raise ValueError("Refusing to downgrade v4 optimizer")
    if stored in (PREVIOUS_SPLIT_MODE, MODE):
        # A v2 checkpoint has already completed some or all of its warm-up.
        groups[0]["schedule"] = mode
        if mode == SYMMETRY_MODE:
            groups[0]["symmetry_profile"] = symmetry_profile
        groups[2]["lr"] = min(scale_cap, max(SCALE_LR_MIN, groups[2]["lr"]))
        return
    policy = groups[0]
    value = groups[-1]
    warmup = WARMUP_ROLLOUTS if fresh else MIGRATION_WARMUP
    if warmup_updates is not None:
        warmup = warmup_updates
    value_lr = value["lr"] if len(groups) == 2 else CRITIC_LR
    options = {k:v for k,v in policy.items() if k not in {"params","lr","role","schedule","warmup_remaining","warmup_total"}}
    groups[:] = [dict(options, params=list(net.parameters()), lr=POLICY_LR, role="actor_encoder",
                      schedule=mode, warmup_total=warmup, warmup_remaining=warmup),
                 dict(value, params=list(critic.parameters()), lr=value_lr, role="critic"),
                 dict(options, params=[log_std], lr=scale_cap, role="log_std")]
    if warmup_updates is not None:
        groups[0]["configured_warmup_updates"] = warmup_updates
    if mode == SYMMETRY_MODE:
        groups[0]["symmetry_profile"] = symmetry_profile


def restore_ppo_optimizer(optimizer, state, net, critic, log_std):
    """Restore the saved groups on the caller's device. Migration is a separate, parent-bound event."""
    stored = state["param_groups"]
    expected = parameter_layout(stored, net, critic, log_std)
    ids = [pid for group in stored for pid in group["params"]]
    if (any(len(g["params"]) != len(params) for g, params in zip(stored, expected, strict=True))
            or len(set(ids)) != len(ids) or not set(state["state"]).issubset(ids)):
        raise ValueError("Invalid saved PPO parameter groups")
    optimizer.param_groups[:] = [dict(optimizer.defaults, params=params) for params in expected]
    optimizer.load_state_dict(state)
    if len(stored) == 3:
        bound_log_std(log_std)
    from simulation.isaaclab.stair_critic_context import align_critic_adam
    align_critic_adam(optimizer, critic)


def finish_adaptive_step(optimizer, proposed, exact_kl, target, rejected):
    policy = optimizer.param_groups[0]
    if policy["warmup_remaining"]:
        policy["warmup_remaining"] -= 1
        return
    if current_layout(optimizer):
        for group, floor, cap in ((policy, POLICY_LR_MIN, POLICY_LR_MAX),
                                  (optimizer.param_groups[2], SCALE_LR_MIN, limits_for(policy["schedule"])[0])):
            accepted = group["lr"]
            if not math.isfinite(accepted) or not floor <= accepted <= cap:
                raise ValueError("Invalid accepted adaptive step")
            # A rejected group's accepted (reduced) proposal carries across rollouts.
            # A quiet independent group can recover even if its peer caused the rejection.
            backtracked = any(group["role"] in candidate["backtrack_groups"] for candidate in rejected)
            if not backtracked and exact_kl < .5 * target:
                group["lr"] = min(cap, accepted * 1.25)
        return
    # Historical experiments retain their original scheduler.
    if rejected:
        overshoot = rejected[0].get("minibatch_kl", rejected[0]["exact_kl"])
        proposed /= 1.5 if overshoot is None or overshoot > 1.5 * target else 1.2
    elif exact_kl < .5 * target:
        proposed *= 1.25
    policy["lr"] = min(POLICY_LR_MAX, max(POLICY_LR_MIN, proposed))
    if policy.get("schedule") == PREVIOUS_SPLIT_MODE:
        optimizer.param_groups[2]["lr"] = PREVIOUS_SCALE_LR
