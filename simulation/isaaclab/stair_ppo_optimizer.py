"""Checkpoint-compatible Adam groups for direct fine-tuning of the released Stair policy."""
import math

import torch

PREVIOUS_MODE = "official-split-adaptive-v1"
MODE = "official-split-adaptive-v2"
POLICY_LR = 1e-5
POLICY_LR_MAX = 3e-5
POLICY_LR_MIN = 1e-8
CRITIC_LR = 3e-4
CRITIC_LR_MAX = 1e-2
SCALE_LR = 1e-3
STD_MIN, STD_MAX = .03, .25
WARMUP_ROLLOUTS = 5
MIGRATION_WARMUP = 3
MINIBATCH_KL_FACTOR = 2.5
BACKTRACK = .5


def adaptive_settings():
    return dict(learning_rate=POLICY_LR, initial_critic_learning_rate=CRITIC_LR,
                critic_learning_rate_max=CRITIC_LR_MAX, log_std_learning_rate=SCALE_LR,
                policy_rate_min=POLICY_LR_MIN, policy_rate_max=POLICY_LR_MAX,
                standard_deviation_limits=[STD_MIN, STD_MAX], minibatch_kl_factor=MINIBATCH_KL_FACTOR,
                fresh_critic_only_rollouts=WARMUP_ROLLOUTS, migration_critic_only_rollouts=MIGRATION_WARMUP,
                ppo_backtrack_factor=BACKTRACK, max_ppo_attempts=math.ceil(math.log2(POLICY_LR_MAX/POLICY_LR_MIN))+1)


def is_adaptive(optimizer):
    return optimizer.param_groups[0].get("schedule") in (MODE, PREVIOUS_MODE)


def current_layout(optimizer):
    return optimizer.param_groups[0].get("schedule") == MODE


@torch.no_grad()
def bound_log_std(log_std):
    if not torch.isfinite(log_std).all().item():
        raise ValueError("Nonfinite PPO exploration log_std")
    log_std.clamp_(math.log(STD_MIN), math.log(STD_MAX))


def parameter_layout(groups, net, critic, log_std):
    """Map serialized role order to live parameters, including the original unsplit Adam."""
    actor, value = list(net.parameters()), list(critic.parameters())
    if len(groups) == 1 and not groups[0].get("schedule"):
        return [[*actor, *value, log_std]]
    policy = groups[0]
    roles = [g.get("role") for g in groups]
    remaining = policy.get("warmup_remaining")
    if (type(remaining) is not int or not 0 <= remaining <= WARMUP_ROLLOUTS
            or not POLICY_LR_MIN <= policy["lr"] <= POLICY_LR_MAX or len(groups) < 2
            or not 0 < groups[1]["lr"] <= CRITIC_LR_MAX):
        raise ValueError("Invalid adaptive PPO learning rate or warm-up countdown")
    if policy.get("schedule") == PREVIOUS_MODE and roles == ["actor_encoder_scale", "critic"]:
        return [[*actor, log_std], value]
    if (policy.get("schedule") == MODE and roles == ["actor_encoder", "critic", "log_std"]
            and groups[2]["lr"] == SCALE_LR and policy.get("warmup_total") in (MIGRATION_WARMUP, WARMUP_ROLLOUTS)
            and remaining <= policy["warmup_total"]):
        return [actor, value, [log_std]]
    raise ValueError("Unrecognized adaptive PPO checkpoint layout")


def split_official_optimizer(optimizer, net, critic, log_std, *, fresh):
    """Activate the three-group schedule once, retaining all existing Adam tensors."""
    groups = optimizer.param_groups
    expected = parameter_layout(groups, net, critic, log_std)
    if any(list(map(id, g["params"])) != list(map(id, seq)) for g, seq in zip(groups, expected, strict=True)):
        raise ValueError("Unexpected live PPO parameter order")
    bound_log_std(log_std)
    if current_layout(optimizer):
        return
    policy = groups[0]
    value = groups[-1]
    warmup = WARMUP_ROLLOUTS if fresh else MIGRATION_WARMUP
    value_lr = value["lr"] if len(groups) == 2 else CRITIC_LR
    options = {k:v for k,v in policy.items() if k not in {"params","lr","role","schedule","warmup_remaining","warmup_total"}}
    groups[:] = [dict(options, params=list(net.parameters()), lr=POLICY_LR, role="actor_encoder",
                      schedule=MODE, warmup_total=warmup, warmup_remaining=warmup),
                 dict(value, params=list(critic.parameters()), lr=value_lr, role="critic"),
                 dict(options, params=[log_std], lr=SCALE_LR, role="log_std")]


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
    if current_layout(optimizer):
        bound_log_std(log_std)
    from simulation.isaaclab.stair_critic_context import align_critic_adam
    align_critic_adam(optimizer, critic)


def finish_adaptive_step(optimizer, proposed, exact_kl, target, rejected):
    policy = optimizer.param_groups[0]
    if policy["warmup_remaining"]:
        policy["warmup_remaining"] -= 1
    elif rejected:
        overshoot = rejected[0].get("minibatch_kl", rejected[0]["exact_kl"])
        proposed /= 1.5 if overshoot is None or overshoot > 1.5 * target else 1.2
    elif exact_kl < .5 * target:
        proposed *= 1.25
    if not math.isfinite(proposed):
        raise ValueError("Nonfinite nominal policy step")
    policy["lr"] = min(POLICY_LR_MAX, max(POLICY_LR_MIN, proposed))
    if current_layout(optimizer):
        optimizer.param_groups[2]["lr"] = SCALE_LR
