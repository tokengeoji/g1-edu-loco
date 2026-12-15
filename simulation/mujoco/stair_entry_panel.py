# Author: Codex (IIC)
"""Matched MuJoCo evaluation of Unitree approach and frozen Stair policy handoff."""
import argparse
import csv
from hashlib import sha256
import json
import math
import platform
import importlib.metadata
from multiprocessing import get_context
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort

from simulation.isaaclab.stair_command import operator_clock_command
from simulation.mujoco.entry_alignment import EntryAlignment, UnitreeFlat
from simulation.policy.rollout import DEFAULT_XML, SIGNS, StairPolicy, VirtualG1
from simulation.policy.prepare import FILES, DEFAULT_MODEL

TERRAINS = dict(up="stairs", down="stairs_down", continuous="stairs_up_down")
MODES = ("none", "yaw", "position", "both", "stair_only")
DT = .02


def digest(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class ModuleSession:
    """ORT-compatible interface for using the checkpoint's actual torch modules."""
    def __init__(self, module):
        self.module = module

    def get_inputs(self):
        return [self]

    name = "obs"

    def run(self, names, values):
        import torch
        with torch.inference_mode():
            return [self.module(torch.from_numpy(values["obs"])).numpy()]


def load_checkpoint(args):
    import torch
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    torch.set_num_threads(1)
    torch.manual_seed(0)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck["progress"].get("initialization_mode") != "author-stair-onnx-finetune-v1":
        raise ValueError("Expected an official Stair fine-tuning checkpoint")
    net = StairMeanPolicy().eval()
    net.load_state_dict(ck["mean_policy"], strict=True)
    return net, ck["progress"]["ppo_updates"]


def reset_pose(robot, flat, y, yaw):
    """All matched arms receive the same supported free-base initial configuration."""
    model, data = robot.model, robot.data
    data.qpos[robot.qidx] = flat.default
    data.qpos[1] = y
    data.qpos[3:7] = (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))
    mujoco.mj_forward(model, data)
    spheres = np.flatnonzero(np.isin(model.geom_bodyid, robot.feet)
                             & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
                             & ((model.geom_contype | model.geom_conaffinity) != 0))
    if len(spheres) != 8:
        raise ValueError(f"Expected eight Unitree sole contact spheres, got {len(spheres)}")
    support_z = robot.truth.get("upper_z_m", 0.) if robot.truth["terrain"] == "stairs_down" else 0.
    data.qpos[2] += support_z - min(data.geom_xpos[spheres, 2] - model.geom_size[spheres, 0])
    mujoco.mj_forward(model, data)
    robot.previous_target = data.qpos[robot.qidx].copy()
    if not robot.audit.observe(robot.limits, robot.previous_target, data.qvel[robot.vidx],
                               data.qfrc_actuator[robot.vidx]):
        raise ValueError("Initial state violates hardware limits")


def body_state(robot):
    velocity = np.empty(6)
    m, d, link = robot.model, robot.data, robot.torso
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, link, velocity, 0)
    rotation = d.xmat[link].reshape(3, 3)
    return (*d.xpos[link, :2], math.atan2(rotation[1, 0], rotation[0, 0]),
            velocity[3], velocity[4], velocity[2])


def run_case(item):
    from simulation.mujoco.stair_entry_score import EntryScore
    args, kind, rise, depth, mode = item
    name = f"{kind}-h{round(1000*rise):03d}-d{round(1000*depth):03d}-{mode}"
    out = args.output / name
    out.mkdir(exist_ok=False)
    net, update = load_checkpoint(args)
    mean = StairPolicy(args.config)
    mean.encoder, mean.actor = ModuleSession(net.encoder), ModuleSession(net.actor)
    robot = VirtualG1(args.xml, TERRAINS[kind], mean.cfg,
                      dict(steps=4, step_height=rise, step_depth=depth, approach_m=args.approach),
                      urdf_path=args.urdf, reference_xml=args.xml)
    flat = UnitreeFlat(robot, args.unitree)
    if not args.stair_release_pose:
        reset_pose(robot, flat, args.y, math.radians(args.yaw))
    score = EntryScore(robot, kind, diagnostic_after_slip=args.diagnostic_after_slip)
    weight = -robot.model.opt.gravity[2] * sum(robot.model.body_mass)
    gate = EntryAlignment("none" if mode == "stair_only" else mode, args.approach, args.distance,
                          load_threshold_n=.1 * weight, command_scale=args.unitree_command_scale)
    start_sha = digest(np.r_[robot.data.qpos,robot.data.qvel])
    stair_gains = robot.kp.copy(), robot.kd.copy()
    # The score owns route progress including both landings.
    robot.descent = robot.continuous = None
    switch_tick = None if mode != "stair_only" else 0
    switch = None
    if switch_tick is None:
        robot.kp, robot.kd = flat.kp, flat.kd
    end = "approach_timeout"
    preceding = None
    poses, pose_times, pose_phase, pose_load, pose_velocity = [], [], [], [], []
    with (out / "trajectory.csv").open("x", newline="") as stream:
        trace = csv.writer(stream)
        trace.writerow(("time_s","phase","torso_x_m","torso_y_m","yaw_rad","vx","vy","wz",
                        "left_load_n","right_load_n","cmd_vx","cmd_vy","cmd_wz","settled_s"))
        for tick in range(math.ceil((args.approach_timeout + args.stair_timeout) / DT)):
            state = body_state(robot)
            cmd = np.zeros(3)
            if switch_tick is None:
                ready = False
                if tick >= 25:
                    # The stop test covers all ten previous solver ticks.
                    cmd, ready = gate.step(*state[:3], preceding[0], 0., preceding[1], *preceding[2], DT)
                if ready:
                    switch_tick = tick
                    robot.kp, robot.kd = stair_gains
                    switch = dict(time_s=robot.data.time, state=list(state), loads=list(score.load_n),
                                  min_load_previous_tick_n=preceding[2].tolist(),
                                  max_speed_previous_tick_m_s=preceding[0],max_yaw_rate_previous_tick=preceding[1],
                                  settled_s=gate.settled_s, zero_cmd_s=gate.zero_command_s,
                                  pre_qpos_sha=digest(robot.data.qpos), pre_qvel_sha=digest(robot.data.qvel))
                elif tick * DT >= args.approach_timeout:
                    break
            # During Unitree control seed Stair's action-history term with the applied
            # physical targets in Stair coordinates, including the first Stair decision.
            if switch_tick is None or (switch is not None and tick == switch_tick):
                mean.prev = ((robot.previous_target * SIGNS - robot.default) / robot.action_scale).astype(np.float32)
            if switch_tick is not None:
                clock = (tick - switch_tick) * 10 + (0 if mode == "stair_only" else 500)
                cmd = np.array(operator_clock_command(clock))
                if (tick - switch_tick) * DT >= args.stair_timeout:
                    end = "stair_timeout"
                    break
            # Flat corrections use the oracle only in SIM. Keep those commands out
            # of the Stair observation history; its operator commands are external.
            target, _ = robot.observe(mean, np.zeros(3) if switch_tick is None else cmd)
            if switch_tick is None:
                target = flat.target(robot, cmd)
                phase = "unitree"
            else:
                phase = "stair"
            if switch is not None and tick == switch_tick:
                switch.update(post_qpos_sha=digest(robot.data.qpos),post_qvel_sha=digest(robot.data.qvel),
                              depth_times=mean.last_frame_times_s.tolist(),
                              actor_input_sha=digest(mean.last_actor_input), depth_input_sha=digest(mean.last_encoder_input),
                              flat_policy_calls=flat.n_calls)
                np.savez_compressed(out / "switch.npz", qpos=robot.data.qpos, qvel=robot.data.qvel,
                                    applied_target=robot.previous_target, command=cmd,
                                    actor_input=mean.last_actor_input,depth=mean.last_encoder_input,
                                    stair_mean=mean.prev, exposure_times=mean.last_frame_times_s)
            if args.record_poses:
                poses.append(robot.data.qpos.copy())
                pose_velocity.append(robot.data.qvel.copy())
                pose_times.append(robot.data.time)
                pose_phase.append(phase)
                pose_load.append(score.load_n.copy())
            trace.writerow((robot.data.time,phase,*state,*score.load_n,*cmd,gate.settled_s))
            score.phase = phase
            preceding = [0., 0., np.full(2,np.inf)]
            def after_step():
                nonlocal end
                reason = score.after_step(cmd)
                # Continue simulation for first-contact diagnostics following a slip
                # failure; the scorer latches the disqualification and its timestamp.
                if switch_tick is None:
                    v = score.pre_twist[0]
                    preceding[0] = max(preceding[0], math.hypot(v[3],v[4]))
                    preceding[1] = max(preceding[1], abs(v[2]))
                    preceding[2] = np.minimum(preceding[2],score.load_n)
                if args.diagnostic_after_slip and reason == "loaded_foot_slip":
                    if score.diagnostic_terminal:
                        end = "diagnostic_" + score.diagnostic_terminal["cause"] + "_after_slip"
                        return True
                    return False
                if reason:
                    end = reason
                    return True
                return False
            if not robot.step(target, before_substep=score.before_step, after_accepted_substep=after_step):
                end = "hardware_limit_exceeded"
                break
            if end not in ("approach_timeout", "stair_timeout"):
                break
            if switch_tick is None and score.first is not None:
                end = "stair_contact_before_switch"
                break
    if args.record_poses:
        np.savez_compressed(out / "poses.npz", qpos=poses, qvel=pose_velocity, time_s=pose_times,
                            phase=pose_phase, loads_n=pose_load)
    score.terminate(end)
    result = dict(case=name, mode=mode, course=kind, rise=rise, depth=depth, update=update,
                  initial_state_sha256=start_sha, switch=switch, end=end, time_s=robot.data.time,
                  hardware=robot.audit.report(), score=score.report(), camera=robot.camera.report())
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(name, end, round(robot.data.time,3), flush=True)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--config",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--unitree",type=Path,required=True,help="Checkout of unitree_rl_lab containing velocity/v0")
    p.add_argument("--urdf",type=Path,required=True,help="Pinned Unitree g1_29dof.urdf for hardware limits")
    p.add_argument("--unitree-command-scale",type=float,default=1.)
    p.add_argument("--xml",type=Path,default=DEFAULT_XML)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--courses",nargs="+",choices=TERRAINS,default=list(TERRAINS))
    p.add_argument("--heights",nargs="+",type=float,default=[.05,.065,.10,.15,.20])
    p.add_argument("--depths",nargs="+",type=float,default=[.275])
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--yaw",type=float,default=10.)
    p.add_argument("--y",type=float,default=.15)
    p.add_argument("--distance",type=float,default=.42)
    p.add_argument("--approach",type=float,default=.85)
    p.add_argument("--approach-timeout",type=float,default=12.)
    p.add_argument("--stair-timeout",type=float,default=16.)
    p.add_argument("--diagnostic-after-slip",action="store_true",help="Continue for contact analysis after strict slip failure; still stop for all other hazards")
    p.add_argument("--record-poses",action="store_true")
    p.add_argument("--stair-release-pose",action="store_true",help="Use the original centered Stair rollout spawn for a separate reference")
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    if args.stair_release_pose and (args.modes != ["stair_only"] or args.y != 0 or args.yaw != 0):
        p.error("--stair-release-pose requires --modes stair_only --y 0 --yaw 0")
    if not (0 < args.unitree_command_scale <= 1) or args.workers < 1:
        p.error("Require 0 < --unitree-command-scale <= 1 and --workers >= 1")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [(args,k,h,d,m) for h in args.heights for d in args.depths for k in args.courses for m in args.modes]
    sim_dir = Path(__file__).resolve().parents[1]
    sources = ("mujoco/stair_entry_panel.py", "mujoco/entry_alignment.py", "mujoco/stair_entry_score.py",
               "mujoco/g1_hardware.py", "mujoco/g1_model_check.py", "mujoco/terrain_scene.py",
               "policy/rollout.py", "policy/stair_depth.py", "policy/training_prep/stair_network.py",
               "isaaclab/stair_course.py", "isaaclab/stair_contacts.py", "isaaclab/stair_slip.py",
               "isaaclab/stair_command.py")
    meta = dict(checkpoint=str(args.checkpoint), sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
                config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                unitree_policy_sha256=UnitreeFlat.policy_sha256,unitree_config_sha256=UnitreeFlat.config_sha256,
                asset_sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in
                    (args.xml,args.urdf,*(args.config / n for n in FILES))},
                python=platform.python_version(), torch=importlib.metadata.version("torch"),
                onnxruntime=ort.__version__,
                mujoco=mujoco.__version__,start_epoch_s=time.time(), cases=len(cases),
                seed=0, deterministic=True, source_sha256={name:sha256((sim_dir / name).read_bytes()).hexdigest()
                    for name in sources})
    (args.output/"parameters.json").write_text(json.dumps(meta,indent=2)+"\n")
    if args.workers == 1:
        for case in cases:
            run_case(case)
    else:
        with get_context("spawn").Pool(args.workers) as pool:
            list(pool.imap_unordered(run_case,cases))


if __name__ == "__main__":
    main()
