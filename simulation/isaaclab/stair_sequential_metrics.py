# Author: Codex
"""Audit the fixed stair reward ledger and report terminal episodes by direction."""
import math

import torch

from simulation.isaaclab.stair_gpu_judge import REASONS
from simulation.isaaclab.stair_sequential import DIRECTIONS, STEPS, TERMS

PROGRESS = ("level", "destination", "start_paid")
RAW = ("edge_feet", "support_feet", "slide_speed", "action_delta_sq")
DIAGNOSTICS = (*PROGRESS, *RAW, "reached", "reward_terms")
REGULARIZERS = ("edge_penetration", "feet_slide", "action_rate")


def critic_metrics(values, returns):
    """Use behavior-critic predictions, before any optimizer step on this window."""
    x, y = values.double(), returns.double()
    error = x - y
    var, mean = torch.var_mean(y, correction=0)
    stats = torch.stack((var, mean, x.mean(), x.std(correction=0), error.var(correction=0),
                         error.square().mean(), error.mean())).tolist()
    if not all(math.isfinite(v) for v in stats):
        raise FloatingPointError("Nonfinite critic predictions or GAE returns")
    var, mean, prediction, std, residual_var, mse, bias = stats
    return dict(explained_variance=1 - residual_var / var if var else None,
                critic_vs_gae=dict(prediction_mean=prediction, prediction_std=std,
                                   return_mean=mean, return_std=math.sqrt(var),
                                   rmse=math.sqrt(mse), bias=bias))


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _direction(data, reason, ticks, indices):
    terminal = reason[:, indices] != 0
    episodes = int(terminal.sum())
    reached = (data["reached"][:, indices] & terminal[..., None]).sum((0, 1))
    levels = data["level"][:, indices]
    passed = ((levels[..., None] > torch.arange(STEPS, device=levels.device))
              & terminal[..., None]).sum((0, 1))
    outcomes = torch.bincount(reason[:, indices].flatten().long(), minlength=len(REASONS)).tolist()
    failures = {key: n for key, n in zip(REASONS[1:], outcomes[1:], strict=True) if key != "complete"}
    complete = outcomes[REASONS.index("complete")]
    edges = int(data["edge_feet"][:, indices].sum())
    supports = int(data["support_feet"][:, indices].sum())
    return dict(lanes=len(indices), episodes=episodes, transitions=int(ticks[:, indices].sum()),
                reach_rates=[_ratio(n, episodes) for n in reached.tolist()],
                pass_rates=[_ratio(n, episodes) for n in passed.tolist()],
                completions=complete, completion_rate=_ratio(complete, episodes),
                edge_violations=edges, tread_supports=supports,
                edge_violation_rate=_ratio(edges, supports), failures=failures)


def _summary(courses, data, reason, ticks, initial):
    """Each row is one training decision or one entire deterministic evaluation episode.

    Snapshot progress before auto-reset. Recover reward events by differencing against
    the previous decision, including the state carried over from the previous window.
    Only terminal snapshots enter episode statistics. Every decision enters reward
    means and the ratio of violating to loaded tread-support foot samples.
    """
    complete = reason == REASONS.index("complete")
    deadline = reason == REASONS.index("deadline")
    fatal = (reason != 0) & ~complete & ~deadline

    def increment(key):
        current = data[key].long()
        prior = torch.cat((initial[key][None], current[:-1] * (reason[:-1] == 0)))
        return current - prior

    # Independent reconstruction catches duplicate 500 Hz charges, wrong coefficients,
    # and event counts that disagree with the pre-reset course state.
    expected = {
        "step": 1.5 * increment("level").double(),
        "destination": 4. * increment("destination").double(),
        "standing": .5 * (increment("start_paid") + complete).double(),
        "time": -.004 * ticks.double(),
        "failure": -10. * fatal.double(),
        "unfinished": -2. * (deadline & ~data["destination"]).double(),
        "edge_penetration": -.08 * data["edge_feet"].double(),
        "feet_slide": -.008 * data["slide_speed"].double(),
        "action_rate": -.0001 * data["action_delta_sq"].double(),
    }
    terms = data["reward_terms"]
    error = float((terms - torch.stack([expected[k] for k in TERMS], dim=-1)).abs().max())
    if not math.isfinite(error):
        raise FloatingPointError("Nonfinite stair rewards or raw measurements")
    if error > 1e-7:
        raise ValueError(f"Stair reward disagrees with physical events, max error {error:g}")
    if ((data["edge_feet"] > data["support_feet"]) | (data["edge_feet"] < 0)
            | (data["support_feet"] > 2 * ticks) | (data["slide_speed"] < 0)
            | (data["action_delta_sq"] < 0)).any():
        raise ValueError("Invalid loaded support or regularization measurements")

    sums = dict(zip(TERMS, terms.sum((0, 1), dtype=torch.float64).tolist(), strict=True))
    count = int(ticks.sum())
    positive = sum(sums[k] for k in ("step", "destination", "standing"))
    ratios = {key: _ratio(-sums[key], positive) for key in REGULARIZERS}
    return dict(reward_sums=sums, reward_means={k: v / count for k, v in sums.items()},
                regularization_to_positive=_ratio(-sum(sums[k] for k in REGULARIZERS), positive),
                regularization_ratios=ratios, reward_max_error=error,
                directions={kind: _direction(data, reason, ticks, [i for i, c in enumerate(courses) if c.kind == kind])
                            for kind in DIRECTIONS})


def rollout_metrics(courses, storage, initial):
    """Remove diagnostics before flattening the PPO batch; keep all checks on device."""
    data = {key: storage.pop(key) for key in DIAGNOSTICS}
    if ((storage["episode_tick"] == 0) & (data["action_delta_sq"] != 0)).any():
        raise ValueError("First policy action after reset must have zero rate penalty")
    metrics = _summary(courses, data, storage["reason"], torch.ones_like(storage["reason"]), initial)
    return {**metrics, **critic_metrics(storage["value"], storage["returns"])}


def evaluation_metrics(rows, courses):
    """Audit CPU judge reports from evaluate_vector_rollout, one episode per lane."""
    if len(rows) != len(courses) or any(row["slot"] != i for i, row in enumerate(rows)):
        raise ValueError("Incomplete or misordered deterministic evaluation")
    for row in rows:
        if not math.isclose(sum(row["reward_terms"].values()), row["reward"], rel_tol=0., abs_tol=1e-7):
            raise ValueError("Evaluation total disagrees with reward ledger")
    support = [row["support"] for row in rows]
    data = {key: torch.tensor([[s[key] for s in support]], dtype=torch.float64) for key in RAW}
    data.update(level=torch.tensor([[s["max_step_reached"] for s in support]]),
                destination=torch.tensor([[s["destination"] for s in support]], dtype=torch.bool),
                start_paid=torch.tensor([[s["start_standing"] for s in support]], dtype=torch.bool),
                reached=torch.tensor([[s["reached"] for s in support]], dtype=torch.bool),
                reward_terms=torch.tensor([[[r["reward_terms"].get(k, 0.) for k in TERMS] for r in rows]],
                                          dtype=torch.float64))
    reason = torch.tensor([[REASONS.index(r["outcome"]) for r in rows]])
    ticks = torch.tensor([[r["policy_steps"] for r in rows]])
    initial = {key: torch.zeros(len(courses), dtype=torch.long) for key in PROGRESS}
    return _summary(courses, data, reason, ticks, initial)
