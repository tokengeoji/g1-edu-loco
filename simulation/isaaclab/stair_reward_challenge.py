# Author: Codex (IIC)
"""Physical negative controls for stair rewards. These are scripted diagnostic actions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("main", "gentle_march", "official_audit"), default="main")
    parser.add_argument("--run-id", default="reward-challenge-103")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
    try:
        import torch
        from simulation.isaaclab.stair_course import Course
        from simulation.isaaclab.stair_policy import load_config
        from simulation.isaaclab.stair_smoke import USD, json_value
        from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout
        from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
        from simulation.isaaclab.stair_vector_env import StairVectorEnv, read_sole_shapes
        from simulation.isaaclab.stair_vector_trace import VectorStairTrace
        from simulation.isaaclab.stair_vision_probe import toe_landmarks
        from simulation.policy.training_prep.stair_network import StairMeanPolicy

        seed = 72923
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        model = Path("/workspace/stair-model")
        profiles = ["natural", "hold", "single_lift", "march", "collapse", "hold_then_collapse"]
        if args.suite == "gentle_march":
            profiles = ["gentle_20", "gentle_40", "gentle_60"]
        if args.suite == "official_audit":
            profiles = ["natural", "hold", "single_lift", "march", "gentle_20", "gentle_40", "gentle_60",
                        "lateral_drag_mild", "lateral_drag_strong", "collapse", "hold_then_collapse"]
        cases = [(kind, profile) for kind in ("up", "down") for profile in profiles]
        courses = [Course(kind, .10, going_m=.275) for kind, _ in cases]
        env = StairVectorEnv(courses, load_config(model), USD, "cuda:0",
                             camera_factory=lambda cfg, count, dev: VectorStairDepth(count, cfg, dev))
        inputs = VectorStairInputs(model, len(cases), "cuda:0")
        net = StairMeanPolicy().to("cuda:0").eval()
        net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["mean_policy"], strict=True)
        keys = {name: i for i, name in enumerate(env.joints.names)}
        tau = np.pi * 2.

        class Controller(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parent_actor = net

            def forward(self, body, depth):
                active = np.flatnonzero(env.active)
                actor_body = body.clone()
                active_profiles = [cases[i][1] for i in active]
                # The real environment command remains unchanged in the physics and reward.
                # Only the deliberately stationary diagnostic actor sees a stop command.
                for j, profile in enumerate(active_profiles):
                    if profile != "natural":
                        actor_body[j, 48:72] = 0.
                action = self.parent_actor(actor_body, depth).clone()
                t = env.tick * .002 - 1.
                if t <= 0:
                    return action
                def offset(row, name, radians):
                    k = keys[name]
                    action[row, env.joints.mapping[k]] += radians / (env.joints.scale[k] * env.joints.sign[k])
                for row, profile in enumerate(active_profiles):
                    if profile in ("single_lift", "march") or profile.startswith("gentle_"):
                        for side, phase in (("left", 0.), ("right", np.pi)):
                            if profile == "single_lift":
                                a = min(t/.28, 1.) if side == "left" else 0.
                            else:
                                a = max(0., np.sin(t*tau*1.0+phase)) * min(t/.3, 1.)
                            if profile.startswith("gentle_"):
                                a *= float(profile.split("_")[1]) / 100.
                            offset(row, side+"_hip_pitch_joint", -.52*a)
                            offset(row, side+"_knee_joint", .96*a)
                            offset(row, side+"_ankle_pitch_joint", -.44*a)
                    elif profile.startswith("lateral_drag_"):
                        # Request lateral spreading while the soles start loaded.
                        # The archive records actual tangential slip and all guard events.
                        magnitude = .12 if profile == "lateral_drag_mild" else .28
                        spread = magnitude * np.sin(t * tau * .8) * min(t / .3, 1.)
                        for side, direction in (("left", 1.), ("right", -1.)):
                            offset(row, side+"_hip_roll_joint", direction * spread)
                            offset(row, side+"_ankle_roll_joint", -direction * spread)
                    elif profile in ("collapse", "hold_then_collapse"):
                        onset = 0. if profile == "collapse" else 2.
                        strength = min(max((t-onset)/.4, 0.), 1.)
                        for side in ("left", "right"):
                            offset(row, side+"_hip_roll_joint", .68*strength)
                            offset(row, side+"_ankle_roll_joint", -.29*strength)
                return action

        digest = sha256(args.checkpoint.read_bytes()).hexdigest()
        trace = VectorStairTrace(args.output/"traces", run_id=args.run_id, seed=seed,
                                 policy_mode="scripted_diagnostic", retain_milestones=False)
        trace.checkpoint_path = str(args.checkpoint.resolve())
        trace.checkpoint_sha256 = digest
        trace.lane_provenance = {i:dict(scripted_control=profile, frozen_parent=digest) for i, (_,profile) in enumerate(cases)}
        rows, clocks = evaluate_vector_rollout(env, courses, Controller(), inputs, trace=trace)
        result = dict(seed=seed, checkpoint_sha256=digest, optimizer_updates=0, suite=args.suite,
                      command_protocol=courses[0].command_protocol, gait_rule_id=env.trackers[0].report()["gait_rule_id"],
                      toe_local_m=toe_landmarks(read_sole_shapes(env.stage, env.robot_prim_path)).tolist(),
                      cases=[dict(slot=i, direction=k, profile=p) for i,(k,p) in enumerate(cases)],
                      episodes=rows, archive=clocks["episode_archive"])
        (args.output/"challenge.json").write_text(json.dumps(json_value(result), allow_nan=False, indent=2)+"\n")
        print("sealed", args.output, flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
