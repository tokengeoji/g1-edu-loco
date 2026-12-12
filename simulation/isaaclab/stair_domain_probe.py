# Author: Codex (IIC)
"""Audit randomized physics and restored nominal conditions in a camera-free Isaac scene."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import traceback


def verify(out):
    import numpy as np
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_domain import PROFILES, StairDomain, domain_profile, sample
    from simulation.isaaclab.stair_lane_layout import lane_layout
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    if domain_profile() != "terrain-friction-v1" or lane_layout() != "centered":
        raise ValueError("Use terrain-friction-v1 and centered lanes to include material readback witnesses")
    courses = [Course("up", .05, going_m=.26) for i in range(4)]
    env = StairVectorEnv(courses, load_config(Path("/workspace/stair-model")), USD, "cuda:0")
    mat = env.domain.materials
    receipt = {}
    for name in PROFILES[1:]:
        env.domain = StairDomain(env, name, mat if name == "terrain-friction-v1" else [])
        seed, rollout = 31001, 12
        if name == "lateral-push-v1":
            while not any(s["start_tick"] for s in sample(name,seed,rollout,env.count,len(env.robot.body_names))):
                rollout += 1
        state = env.reset(reset_profile="release", training_domain=(seed,rollout))
        train = env.reset_metadata
        first = json.dumps(train["domain_randomization"]["samples"], sort_keys=True).encode()
        raw = env.joints.q_default.new_full((env.count,29),.3)
        if name == "pd-gains-v1":
            velocity = torch.full_like(state["dq"],.1)
            env._write_state(state["root"], state["q"], velocity, torch.zeros_like(velocity))
            env.state = env._read_state()
        if name == "entry-pose-v1":
            q = state["torso_pose"][:,3:]
            yaw = torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
            actual = torch.stack((state["torso_pose"][:,1], yaw), dim=1).cpu().numpy()
            measured = actual - np.array(train["baseline_torso_xy_yaw"])[:,1:]
            desired = np.array([[s["y_m"],s["yaw_rad"]] for s in train["domain_randomization"]["samples"]])
            np.testing.assert_allclose(measured,desired,atol=5e-5,rtol=0)
            train["domain_randomization"]["readback"]["measured_y_yaw"] = measured.tolist()
        if name == "lateral-push-v1":
            # Isolate one scheduled impulse in free flight, where contact cannot cause horizontal momentum.
            env.domain.push(min(env.domain.pushes))
            env.sim.step(render=False)
            env.robot.update(.002)
            mass = env.view.get_masses().to(env.device)
            momentum = (mass*env.robot.data.body_com_vel_w[:,:,1]).sum(1).cpu().numpy()
            dr = train["domain_randomization"]
            expected = np.array([s["force_y_n"] * n * .002 for s,n in zip(dr["samples"],dr["applied_push_ticks"])])
            np.testing.assert_allclose(momentum,expected,atol=3e-5,rtol=.02)
            dr["readback"].update(measured_horizontal_momentum_kg_m_s=momentum.tolist(),
                                  requested_horizontal_impulse_ns=expected.tolist())
        else:
            before = env.state
            targets = env._targets(raw)
            if name == "pd-gains-v1":
                expected = (env.joints.kp*(targets["applied_target"]-before["q"])-env.joints.kd*before["dq"]
                            ).clamp(-env.joints.torque,env.joints.torque)
                errors = []
                def read(world):
                    if world.tick==1:
                        errors.append(float((world.view.get_dof_actuation_forces()-expected).abs().max()))
                env.advance_issued_targets(0,np.zeros((env.count,3)),targets,after_substep=read)
                assert len(errors)==1 and errors[0]<1e-6
                train["domain_randomization"]["readback"]["max_requested_vs_engine_pd_torque_error_nm"] = errors[0]
            else:
                env.advance_issued_targets(0,np.zeros((env.count,3)),targets)
        env.reset(reset_profile="release")
        nominal = env.reset_metadata
        env.reset(reset_profile="release", training_domain=(seed,rollout))
        again = json.dumps(env.reset_metadata["domain_randomization"]["samples"],sort_keys=True).encode()
        assert again == first
        env.reset(reset_profile="release")
        receipt[name] = dict(train=train, nominal=nominal, seed=seed, rollout=rollout,
                             sample_sha256=sha256(first).hexdigest(), repeat_identical=True)
        (out / "readback.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
        print("DOMAIN_READBACK",name,flush=True)


def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    app=AppLauncher(headless=True,enable_cameras=False,device="cuda:0").app
    try:
        verify(args.output)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)


if __name__=="__main__":
    main()
