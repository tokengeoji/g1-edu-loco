# Author: Codex (IIC)
"""Collect registered stochastic exploration rollouts with the original Stair mean and LAB guard."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "preflight"))
from closed_loop import TRAJECTORY, save
from simulation.policy import rollout
from simulation.policy.check_episode import validate
from simulation.policy.prepare import FILES

PLAN_SHA = "e99f72103a9046fe7b26cb2d9c47d650b7749c2965c56a024818dff539fefa0f"


class ExplorationPolicy(rollout.StairPolicy):
    def __init__(self, path, sigma, seed):
        super().__init__(path)
        self.sigma = np.float32(sigma)
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.means = []
        self.epsilons = []

    def action(self, *inputs):
        mean = super().action(*inputs)
        epsilon = self.rng.standard_normal(29).astype(np.float32)
        self.means.append(mean.copy())
        self.epsilons.append(epsilon)
        self.prev = mean + self.sigma * epsilon
        return self.prev


def run_one(task):
    selection, sigma, settings = task
    sid = selection["spawn_seed"]
    out = settings.output / f"S{int(round(100*sigma)):02d}-seed{sid}"
    out.mkdir()
    model = ExplorationPolicy(settings.checkpoint, sigma, selection["innovation_seed"])
    a = argparse.Namespace(xml=settings.xml, checkpoint=settings.checkpoint, output=out, speed=.5, seconds=12,
                           seed=sid, initial_y_m=selection["initial_y_m"], initial_knee_offset_rad=0.,
                           depth_delay_ticks=0, landing_hold_s=0., viewer=False, show_depth=False, full_trace=True,
                           source_commit=settings.base_commit, terrain="stairs", steps=4, step_height=.05,
                           step_depth=.35, approach_m=.85, slope_deg=None)
    a.terrain_settings = rollout.terrain_options(a)
    try:
        with (out / "trajectory.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(TRAJECTORY)
            report = rollout.run(a, writer, model)
        save(out / "result.json", report)
        meta = json.loads((out / "manifest.json").read_text())
        meta.update(innovation_seed=selection["innovation_seed"], exploration_std=sigma, optimizer_steps=0,
                    plan_sha256=PLAN_SHA, exploration_runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        save(out / "manifest.json", meta)
        means = np.stack(model.means)
        eps = np.stack(model.epsilons)
        with np.load(out / "policy_steps.npz") as policy:
            actions = policy["action"]
            np.testing.assert_array_equal(actions, means + np.float32(sigma) * eps)
            np.testing.assert_array_equal(policy["previous_action"][1:], actions[:-1])
            np.testing.assert_array_equal(policy["previous_action"][0], np.zeros(29, np.float32))
            np.testing.assert_array_equal(policy["body_history"][:,-29:], policy["previous_action"])
            fields = dict(run_id=out.name, inference_id=policy["inference_id"], time_s=policy["time_s"],
                          mean=means, epsilon=eps, sampled_raw=actions, sigma=sigma)
            if sigma:
                z = (actions.astype(np.float64) - means.astype(np.float64)) / sigma
                fields["old_log_prob_raw"] = -0.5 * (np.square(z) + np.log(2*np.pi*sigma**2)).sum(axis=1)
            np.savez_compressed(out / "exploration.npz", **fields)
        validate(out)
        return {"run_id":out.name, "status":"VALID", "outcome":report["outcome"]}
    except Exception as exc:
        save(out / "invalid.json", {"status":"INVALID","reason":f"{type(exc).__name__}: {exc}"})
        return {"run_id":out.name, "status":"INVALID", "error":str(exc)}


def bridge(reference, output):
    checked = 0
    for name in ("depth_frames", "policy_steps", "commands", "physics_steps"):
        with np.load(reference / (name + ".npz")) as prior, np.load(output / (name + ".npz")) as replay:
            if set(prior) != set(replay):
                raise ValueError(f"{name} field mismatch")
            for key in set(prior) - {"run_id", "episode_id"}:
                np.testing.assert_array_equal(prior[key], replay[key])
                checked += 1
    p = json.loads((reference / "result.json").read_text())
    q = json.loads((output / "result.json").read_text())
    for key in ("outcome", "sim_time_s", "hardware_limits"):
        if p[key] != q[key]:
            raise ValueError(f"Deterministic bridge {key} mismatch")
    return dict(status="PASS", source_run=reference.name, bridge_run=output.name,
                equal_fields_except_ids=checked, outcome=q["outcome"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--xml", type=Path, default=rollout.DEFAULT_XML)
    p.add_argument("--checkpoint", type=Path, default=rollout.DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    planfile = HERE / "plan.json"
    if hashlib.sha256(planfile.read_bytes()).hexdigest() != PLAN_SHA:
        raise ValueError("Registration changed")
    plan = json.loads(planfile.read_text())
    fixed = plan["fixed_inputs"]
    if (hashlib.sha256(args.xml.read_bytes()).hexdigest() != fixed["xml_sha"] or
            FILES["exported/actor.onnx"] != fixed["stair_actor_sha"] or
            FILES["exported/0-depth_encoder.onnx"] != fixed["stair_encoder_sha"]):
        raise ValueError("Model identity differs from registered inputs")
    args.base_commit = plan["base_commit"]
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(planfile, args.output / planfile.name)
    first = plan["runs"][0]
    zero = run_one((first, 0.0, args))
    if zero["status"] != "VALID":
        raise ValueError(f"Bridge invalid: {zero}")
    save(args.output / "bridge.json",
         bridge(args.matrix / "M1" / first["baseline_id"], args.output / zero["run_id"]))
    tasks = [(s, sigma, args) for s in plan["runs"] for sigma in plan["sigmas"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, tasks))
    save(args.output / "executions.json", rows)
    return int(any(r["status"] != "VALID" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
