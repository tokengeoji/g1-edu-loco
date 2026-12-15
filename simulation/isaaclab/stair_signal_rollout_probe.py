# Author: Codex (IIC)
"""Run single-factor sampling checks against the calibrated slip rule in a reused Isaac scene."""
import argparse
import json
import os
from pathlib import Path


def run(args):
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_critic_context import make_stair_critic
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD, load_checkpoint_policy
    from simulation.isaaclab.stair_vector_collect import collect_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.isaaclab.stair_vector_trace import VectorStairTrace

    device = "cuda:0"
    torch.set_num_threads(1)
    model = Path("/workspace/stair-model")
    actor, provenance = load_checkpoint_policy(args.parent)
    actor = actor.to(device)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    courses = [Course(k, .05, going_m=.26) for k in ("up", "down", "continuous")]
    env = StairVectorEnv(courses, load_config(model), USD, device,
                         camera_factory=lambda cfg, n, dev: VectorStairDepth(n, cfg, dev))
    policy = VectorStairInputs(model, len(courses), device)
    results = {}
    arms = (("control", None, None), ("bounded", "G1_STAIR_TRAIN_CONTACT","bounded-contact-v1"),
            ("sampled_validation", "G1_STAIR_TRAIN_CONTACT","bounded-contact-v1"),
            ("value", "G1_STAIR_CRITIC_CONTEXT","contact-terrain-v1"),
            ("gamma", "G1_STAIR_DISCOUNT",".99"))
    for arm, variable, setting in arms:
        if variable:
            os.environ[variable] = setting
        critic = make_stair_critic(device)
        critic.load_state_dict(parent["critic"])
        trace = VectorStairTrace(args.output/arm, run_id=arm, seed=31001, policy_mode="ppo_sample", retain_milestones=False)
        trace.checkpoint_sha256 = provenance["sha256"]
        trace.checkpoint_path = str(args.parent)
        torch.manual_seed(31001)
        batch, reports, meta = collect_vector_rollout(
            env, courses, None, critic, parent["log_std"].to(device), actor, policy, trace=trace,
            command_experiment=dict(mode="random-speed-entry-v3", seed=31001, rollout=0),
            training_identity=None if arm=="sampled_validation" else (31001,0))
        if variable:
            del os.environ[variable]
        lanes = []
        for idx, report in enumerate(reports):
            sel = batch["slot"] == idx
            strict_first = report["support"].get("strict_first_contact_violation")
            if strict_first and report["outcome"]=="complete":
                raise RuntimeError("A strict violation received completion credit")
            lanes.append(dict(course=courses[idx].kind, outcome=report["outcome"],
                              ticks=report["accepted_ticks"], strict_first=strict_first,
                              raw_return=report["reward"], first_return_target=float(batch["returns"][sel][0])))
        archive = meta["episode_archive"]
        if not torch.isfinite(batch["critic_input"]).all() or archive["status"]!="recorded":
            raise RuntimeError("Invalid feature or incomplete physical archive")
        results[arm] = dict(lanes=lanes, rows=len(batch["slot"]), critic_width=meta["critic_feature_width"],
                            gamma=meta["ppo_gamma"], train_contact=meta["training_contact_profile"],
                            receipt=str(args.output/arm/archive["receipt_path"]),
                            receipt_sha256=archive["receipt_sha256"],dataset_sha256=archive["dataset_sha256"])
        (args.output/"summary.json").write_text(json.dumps(dict(parent_sha256=provenance["sha256"],
            seed=31001, slip_estimator=env.slip_estimator, arms=results), indent=2)+"\n")


if __name__=="__main__":
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    app=AppLauncher(headless=True,enable_cameras=True,device="cuda:0").app
    try:
        run(args)
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)
