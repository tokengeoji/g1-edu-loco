"""Optimizer state and KL scheduling for direct fine-tuning of the released Stair policy."""
import math

MODE = "official-split-adaptive-v1"
POLICY_LR = 1e-5
POLICY_LR_MAX = 3e-5
POLICY_LR_MIN = 1e-8
CRITIC_LR = 3e-4
WARMUP_ROLLOUTS = 5
BACKTRACK = .5


def adaptive_settings():
    return dict(learning_rate=POLICY_LR, initial_critic_learning_rate=CRITIC_LR,
                policy_rate_min=POLICY_LR_MIN, policy_rate_max=POLICY_LR_MAX,
                fresh_critic_only_rollouts=WARMUP_ROLLOUTS, ppo_backtrack_factor=BACKTRACK,
                max_ppo_attempts=math.ceil(math.log2(POLICY_LR_MAX / POLICY_LR_MIN)) + 1)


def is_adaptive(optimizer):
    return optimizer.param_groups[0].get("schedule") == MODE


def split_official_optimizer(optimizer, net, critic, log_std, *, fresh):
    """Reassign live parameter objects, preserving their Adam steps and moments exactly."""
    legacy, = optimizer.param_groups
    actor_parameters = list(net.parameters())
    critic_parameters = list(critic.parameters())
    expected = [*actor_parameters, *critic_parameters, log_std]
    if list(map(id, legacy["params"])) != list(map(id, expected)):
        raise ValueError("Unknown legacy optimizer parameter order")
    options = {k: v for k, v in legacy.items() if k not in {"params", "lr"}}
    legacy.update(params=[*actor_parameters, log_std], lr=POLICY_LR, role="actor_encoder_scale",
                  schedule=MODE, warmup_remaining=WARMUP_ROLLOUTS if fresh else 0)
    optimizer.add_param_group(dict(options, params=critic_parameters, lr=CRITIC_LR, role="critic"))


def restore_ppo_optimizer(optimizer, state, net, critic, log_std):
    """Load a historical single-group or a saved adaptive checkpoint on the caller's device."""
    groups = state["param_groups"]
    if len(groups) == 2:
        actor, value = groups
        remaining = actor.get("warmup_remaining")
        if (actor.get("schedule") != MODE or actor.get("role") != "actor_encoder_scale"
                or value.get("role") != "critic" or type(remaining) is not int
                or not 0 <= remaining <= WARMUP_ROLLOUTS
                or not POLICY_LR_MIN <= actor["lr"] <= POLICY_LR_MAX or value["lr"] != CRITIC_LR):
            raise ValueError("Unrecognized adaptive PPO checkpoint")
        if not is_adaptive(optimizer):
            split_official_optimizer(optimizer, net, critic, log_std, fresh=False)
    elif len(groups) != 1 or is_adaptive(optimizer):
        raise ValueError("Invalid PPO optimizer layout")
    optimizer.load_state_dict(state)
    from simulation.isaaclab.stair_critic_context import align_critic_adam
    align_critic_adam(optimizer, critic)


def finish_adaptive_step(optimizer, proposed, exact_kl, target, rejected):
    policy = optimizer.param_groups[0]
    if policy["warmup_remaining"]:
        policy["warmup_remaining"] -= 1
    elif rejected:
        # Apply only a gradual correction to the durable proposal. Full-batch
        # rollback/backtracking changes the actor rate for this candidate alone.
        overshoot = rejected[0]["exact_kl"]
        proposed /= 1.5 if overshoot is None or overshoot > 1.5 * target else 1.2
    elif exact_kl < .5 * target:
        proposed *= 1.25
    if not math.isfinite(proposed):
        raise ValueError("Nonfinite nominal policy step")
    policy["lr"] = min(POLICY_LR_MAX, max(POLICY_LR_MIN, proposed))
