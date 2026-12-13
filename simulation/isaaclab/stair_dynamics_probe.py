# Author: Codex (IIC)
"""Measure alternative guarded drivetrains and support-height resets in fresh Isaac scenes."""
import argparse
from hashlib import sha256
import json
import traceback
from pathlib import Path


def run(args):
    import numpy as np
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD, json_value, load_checkpoint_policy
    from simulation.isaaclab.stair_sole_geometry import sole_lower_z, sole_tensors
    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.isaaclab.stair_vector_trace import VectorStairTrace

    class ImpactTrace(VectorStairTrace):
        def start(self, env, net, log_std=None, *, heading_penalty=False):
            super().start(env, net, log_std, heading_penalty=heading_penalty)
            soles = sole_tensors(env.stage, env.robot_prim_path, env.lanes_t)
            floors = env.lanes_t.new_tensor([course.spawn_floor_z for course in env.courses])
            self.initial_clearance = (sole_lower_z(env.state["foot_pose"], soles) - floors[:, None]).tolist()
            self.loads = []

        def substep(self, env, admitted, action_tick, requested, applied, contacts, nonfoot_by_link, headings,
                    point_contacts=None):
            super().substep(env, admitted, action_tick, requested, applied, contacts, nonfoot_by_link, headings,
                            point_contacts)
            if env.tick <= 250:
                loads = np.zeros((env.count, 2))
                for lane, body, _, rows in point_contacts:
                    if body < 2:
                        loads[lane, body] += (rows[:, 0].clip(0) * rows[:, 6].clip(0, 1)).sum()
                self.loads.append(loads)

    torch.set_num_threads(1)
    torch.manual_seed(31001)
    model = Path("/workspace/stair-model")
    actor, parent = load_checkpoint_policy(args.checkpoint)
    courses = [Course(kind, .05, going_m=.26) for kind in ("up", "down", "continuous")]
    policy = VectorStairInputs(model, len(courses), "cuda:0")
    env = StairVectorEnv(courses, load_config(model), USD, "cuda:0",
                         camera_factory=lambda cfg, count, dev: VectorStairDepth(count, cfg, dev))
    trace = ImpactTrace(args.output / "traces", run_id=args.output.name, seed=31001, policy_mode="student_mean",
                        retain_milestones=False)
    trace.checkpoint_path = str(args.checkpoint)
    trace.checkpoint_sha256 = parent["sha256"]
    spec = dict(mode="random-speed-entry-v3", seed=31001, rollout=0)
    reports, meta = evaluate_vector_rollout(env, courses, actor.to("cuda:0"), policy, trace=trace,
                                            command_experiment=spec)
    loads = np.stack(trace.loads)
    load_path = args.output / "foot-upward-loads.npy"
    np.save(load_path, loads)
    metrics = []
    for lane, report in enumerate(reports):
        total = loads[:, lane].sum(axis=1)
        hit = np.flatnonzero(total > 0)
        metrics.append(dict(course=courses[lane].kind, mass_kg=float(env.all_masses[lane]),
                            onset_tick=int(hit[0]+1) if len(hit) else None, ticks_measured=len(loads),
                            peak_n=float(total.max()), peak_bw=float(total.max()/(env.all_masses[lane]*9.81)),
                            outcome=report["outcome"], accepted_ticks=report["accepted_ticks"],
                            support=report["support"], reward=report["reward"]))

    j = env.joints
    raw = torch.full((len(courses), 29), 8., device=env.device)
    env.reset()
    target = env._targets(raw)
    excess = (target["position_target"] - env.state["q"]).abs() - j.speed / 50
    beyond = excess > 0
    gap = (target["applied_target"] - target["position_target"]).abs()
    assert bool(beyond.any())
    assert bool((target["applied_target"] >= j.lower).all() and (target["applied_target"] <= j.upper).all())
    assert (float(gap.max()) == 0) == (j.dynamics["target_limit"] == "position-only")
    assert all(not bool(torch.count_nonzero(getter())) for getter in
               (env.view.get_dof_stiffnesses, env.view.get_dof_dampings))
    receipt = dict(parent=parent, seed=31001, geometry=dict(rise_m=.05, going_m=.26), commands=spec,
                   reset=env.reset_metadata, initial_sole_clearance_m=trace.initial_clearance, joints=j.contract(),
                   switch_probe=dict(joints_exceeding_legacy_slew=int(beyond[0].sum()), max_target_gap_rad=float(gap.max()),
                                     max_implicit_stiffness=float(env.view.get_dof_stiffnesses().abs().max()),
                                     max_implicit_damping=float(env.view.get_dof_dampings().abs().max())),
                   ticks_per_second=500, load_path=str(load_path), load_sha256=sha256(load_path.read_bytes()).hexdigest(),
                   reports=metrics, episode_archive=meta["episode_archive"])
    with (args.output / "result.json").open("x") as stream:
        json.dump(json_value(receipt), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("DYNAMICS_PROBE_COMPLETE", [(r["course"],r["peak_n"],r["outcome"]) for r in metrics], flush=True)


def check_serial(args):
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_env import StairEnv
    from simulation.isaaclab.stair_policy import StairInputs
    from simulation.isaaclab.stair_smoke import USD, load_checkpoint_policy

    actor, parent = load_checkpoint_policy(args.checkpoint)
    policy = StairInputs(Path("/workspace/stair-model"), "cuda:0", net=actor)
    course = Course("up", .05, going_m=.26)
    env = StairEnv([course], policy, USD, "cuda:0")
    initial = env.reset(course, 0)
    env.expose(initial)
    action = env.act(initial)
    result = env.integrate(initial, action)
    assert result["accepted"] and env.tick == 1
    receipt = dict(parent=parent, tick=env.tick, reset=env.reset_metadata,
                   active_armature=env.view.get_dof_armatures()[0].tolist(),
                   release_armature=env.joints.release_armature.tolist(), torque_nm=env.state()["torque"].tolist(),
                   implicit_gain_max=[float(get().abs().max()) for get in
                                      (env.view.get_dof_stiffnesses, env.view.get_dof_dampings)])
    if env.joints.dynamics["armature"] == "release":
        assert torch.equal(env.view.get_dof_armatures()[0].to(env.device), env.joints.release_armature)
    (args.output / "serial.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("SERIAL_DYNAMICS_COMPLETE", env.tick, flush=True)


def check_training_switch(args):
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_dynamics import training_armature_profile
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD, load_checkpoint_policy
    from simulation.isaaclab.stair_train import make_critic
    from simulation.isaaclab.stair_vector_collect import collect_vector_rollout, evaluate_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv

    if training_armature_profile() != "release-v1":
        raise ValueError("Expected the training-only release-v1 armature profile")
    model = Path("/workspace/stair-model")
    actor, parent = load_checkpoint_policy(args.checkpoint)
    actor = actor.cuda()
    courses = [Course(kind, .05, going_m=.26) for kind in ("up", "down", "continuous")]
    env = StairVectorEnv(courses, load_config(model), USD, "cuda:0",
                         camera_factory=lambda cfg, count, dev: VectorStairDepth(count, cfg, dev))
    inputs = VectorStairInputs(model, len(courses), "cuda:0")
    records = []

    def readback(stage, mode):
        target = env.joints.release_armature if mode == "release" else env.joints.asset_armature
        live = env.view.get_dof_armatures().cpu()
        assert live.shape == (len(courses), 29) and torch.equal(live, target.cpu().expand_as(live))
        records.append(dict(stage=stage, mode=mode, lanes=live.tolist()))

    readback("fresh", "asset")
    argspec = dict(mode="random-speed-entry-v3", seed=31001, rollout=0)
    if args.armature_switch == "shared":
        phase = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        critic = make_critic("cuda:0")
        critic.load_state_dict(phase["critic"])
        def train():
            collect_vector_rollout(env, courses, 1, critic, phase["log_std"].cuda(), actor, inputs,
                                   training_identity=(31001, parent["ppo_updates"]+1))
        train()
        readback("training", "release")
        train()
        readback("repeated_training_reset", "release")
    reports, _ = evaluate_vector_rollout(env, courses, actor, inputs, command_experiment=argspec)
    readback("frozen_curriculum_evaluation", "asset")
    if args.armature_switch == "shared":
        train()
        readback("subsequent_training", "release")
        env.reset()
        readback("nominal_reset", "asset")
    result = dict(parent=parent, profile=training_armature_profile(), process=args.armature_switch,
                  joints=env.robot.joint_names, nominal=env.joints.asset_armature.tolist(),
                  release=env.joints.release_armature.tolist(), readbacks=records,
                  outcomes=[r["outcome"] for r in reports])
    with (args.output / "switch.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--serial", action="store_true")
    modes.add_argument("--armature-switch", choices=("shared", "independent"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
    try:
        if args.armature_switch:
            check_training_switch(args)
        else:
            (check_serial if args.serial else run)(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
