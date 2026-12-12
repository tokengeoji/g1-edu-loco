# Author: Codex (IIC)
"""Full-course paired frozen-policy trials with measured collider and pixel isolation."""
import argparse
import fcntl
from collections import defaultdict, deque
from hashlib import file_digest
from itertools import product
import json
import os
from pathlib import Path
from random import Random

import numpy as np

from simulation.isaaclab.stair_lane_layout import render_offsets
from simulation.isaaclab.stair_vision_probe import MODES, LANDMARK, PhysicsTrace, arr, digest
from simulation.isaaclab.stair_command import FORWARD_INTERVALS, OPERATOR_CLOCK_PROTOCOL, command_protocol, operator_clock_command

KINDS = ("up", "down", "continuous")
SEEDS = (90413, 91189)
NOMINAL_RISES = (.05, .065, .10, .15, .20)
NOMINAL_GOINGS = (.25, .26, .275, .29, .30)


def trial_grid(block):
    if block == "distance20":
        rows = []
        for kind, repeat, near in product(KINDS, (0, 1), (True, False)):
            edge, opposite = (.59, 1.11) if near else (1.11, .59)
            distance = "near" if near else "far"
            seed = SEEDS[repeat]
            key = f"{block}/{kind}/{seed}/{distance}"
            for mode in MODES:
                rows.append(dict(case_id=f"{key}/{mode}", pair_id=key, course=kind, seed=seed,
                    mode=mode, distance=distance, rise_m=.20, going_m=.275,
                    first_riser_x_m=edge, opposite_x_m=opposite,
                    first_tread_z_m=.60 if kind == "down" else .20, start_surface_z_m=.80 if kind == "down" else 0.,
                    reset_delta=dict(x_m=(.014 if repeat else -.014), y_m=0., yaw_rad=0.),
                    friction=(1., 1.), delay_exposures=0, first_stair_contact=None, first_riser_collision=None,
                    landmark=LANDMARK))
        Random(85109).shuffle(rows)
        for i, row in enumerate(rows):
            row["slot"] = i
        return rows
    nominal = block.startswith("nominal")
    rows = []
    if nominal:
        repeat = int(block[-1])
        cells = product(KINDS, NOMINAL_RISES, NOMINAL_GOINGS, (repeat,))
    else:
        rise = {"heldout10": .10, "heldout20": .20}[block]
        cells = product(KINDS, (rise,), (.265, .285), (0, 1))
    for kind, rise, going, repeat in cells:
        seed = SEEDS[repeat]
        key = f"{block}/{kind}/{rise}/{going}/{seed}"
        rng = Random(key)
        if nominal:
            edge = opposite = .85
            x = 0. if repeat == 0 else rng.choice((-.08, .08))
            yaw = 0.
            friction = (1., 1.)
            delay = 0
        else:
            near = repeat == 0
            edge, opposite = ((.59, 1.11) if near else (1.11, .59))
            x, yaw = rng.uniform(-.012, .012), rng.uniform(-.012, .012)
            # Assign sensor and friction independently across geometry strata.
            bit = int(going == .285)
            direction = KINDS.index(kind)
            h = int(rise == .20)
            friction = ((.60, .50), (1.30, 1.15))[(bit + repeat + direction) % 2]
            delay = 2 * ((h + repeat + direction) % 2)
        for mode in (("normal",) if nominal else MODES):
            rows.append(dict(case_id=f"{key}/{mode}", pair_id=key, course=kind, seed=seed,
                mode=mode, distance=("nominal" if nominal else ("near" if repeat == 0 else "far")),
                rise_m=rise, going_m=going, first_riser_x_m=edge, opposite_x_m=opposite,
                first_tread_z_m=rise * (3 if kind == "down" else 1), start_surface_z_m=rise * (4 if kind == "down" else 0),
                reset_delta=dict(x_m=x,y_m=0.,yaw_rad=yaw), friction=friction, delay_exposures=delay,
                first_stair_contact=None, first_riser_collision=None, landmark=LANDMARK))
    Random(85109).shuffle(rows)
    for i, row in enumerate(rows):
        row["slot"] = i
    return rows


def record_pixel_bounds(env, axial, meta, sampled):
    """Backproject every stereo-valid ray in the actual optical frame and enabled 3m range."""
    import torch
    from isaaclab.utils.math import quat_apply
    camera = env.camera
    k = meta["dense_intrinsics"]
    u = (camera.col + .5 - k[:,0,2,None,None]) / k[:,0,0,None,None]
    v = (camera.row + .5 - k[:,1,2,None,None]) / k[:,1,1,None,None]
    native = torch.stack((axial, -axial * u, -axial * v), dim=-1)
    pose = meta["scene_pose_readback_w"][:,0]
    world = pose[:,None,None,:3] + quat_apply(pose[:,None,None,3:].expand(*native.shape[:-1],4), native)
    dy = (world[...,1]-env.lanes_t[:,None,None]).abs()
    sampled["valid"].append(arr(torch.isfinite(dy).sum((1,2))))
    sampled["max_abs_world_y_minus_lane"].append(arr(torch.nan_to_num(dy, nan=0., posinf=0., neginf=0.).amax((1,2))))
    if len(sampled["valid"]) == 1:
        sampled["first_valid_depth_m"] = arr(axial).copy()
        sampled["first_left_pose_w"] = arr(pose).copy()
        sampled["first_intrinsics"] = arr(k).copy()


class EvaluationTrace(PhysicsTrace):
    """Record the physical witness required to independently grade first-step clearance and loading."""
    def __init__(self, env, rows, *, archive_poses=False):
        super().__init__(env, rows)
        self.archive_poses = archive_poses
        self.torso_poses = [[] for row in rows]
        self.surfaces = sorted(set.union(*(set(course.surface_names) for course in env.courses)))
        self.surface_index = {name: i for i, name in enumerate(self.surfaces)}
        self.first_step_loads = [[] for _ in rows]
        self.first_step_poses = [[] for _ in rows]

    def reject(self, lane, rejection):
        super().reject(lane, rejection)
        self.rows[lane]["joint_limit_violations"] = rejection["violations"]

    def substep(self, env, admitted, action_tick, requested, applied, contacts, nonfoot, heading, contact_points):
        super().substep(env, admitted, action_tick, requested, applied, contacts, nonfoot, heading, contact_points)
        poses = arr(env.state["foot_pose"])
        torso = arr(env.state["torso_pose"]) if self.archive_poses else None
        for lane in np.flatnonzero(admitted):
            if self.archive_poses:
                self.torso_poses[lane].append(torso[lane].copy())
            forces = np.zeros((2,len(self.surfaces),3), dtype=np.float64)
            for contact in contacts[lane]:
                f = forces[contact.foot, self.surface_index[contact.surface]]
                f[0] += contact.normal_n
                if contact.is_top:
                    f[1] += contact.normal_n
                    f[2] += contact.normal_n * contact.slip_m_s
            self.first_step_loads[lane].append(forces)
            self.first_step_poses[lane].append(poses[lane].copy())

    def accepted_physics(self):
        counts = [len(row) for row in self.first_step_loads]
        slots = np.repeat(np.arange(len(counts), dtype=np.int16), counts)
        combine = lambda values: np.concatenate([np.asarray(rows) for rows in values if len(rows)])
        return dict(physics_slot=slots, physics_accepted_tick=combine([np.arange(1,n+1) for n in counts]),
                    physics_foot_pose=combine(self.first_step_poses), physics_torso_pose=combine(self.torso_poses),
                    physics_foot_surface_load=combine(self.first_step_loads))

    def score_first_steps(self, courses, rows):
        from simulation.isaaclab.stair_first_step_credit import first_step_credit
        for i, row in enumerate(rows):
            n = row["end_tick"]
            if len(self.first_step_loads[i]) != n:
                raise ValueError("Accepted physics history has a missing tick")
            guards = np.zeros(n, dtype=bool)
            if n and row["outcome"] not in ("complete", "collector_cut", "hardware_limit_exceeded"):
                guards[-1] = True
            row["qualified_first_step"] = first_step_credit(courses[i],np.arange(1,n+1),
                np.asarray(self.first_step_poses[i]).reshape(n,2,7),
                np.asarray(self.first_step_loads[i]).reshape(n,2,len(self.surfaces),3),self.surfaces,
                row["support"]["support_threshold_n"],arr(self.toes),forbidden=guards)


def execute(args, rows):
    import torch
    from simulation.isaaclab.stair_course import Course, GAIT_RULE_ID
    from simulation.isaaclab.stair_env import spawn_course
    from simulation.isaaclab.stair_smoke import USD, json_value
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.policy.training_prep.stair_network import StairMeanPolicy
    from pxr import UsdGeom, UsdPhysics, UsdShade
    n = len(rows)
    use_cf = not args.block.startswith("nominal")
    external = command_protocol() == OPERATOR_CLOCK_PROTOCOL
    cfg_path = Path("/workspace/stair-model")
    def course(row, edge_key):
        result = Course(row["course"],row["rise_m"], going_m=row["going_m"],approach_m=row[edge_key])
        result.terrain_static_friction, result.terrain_dynamic_friction = row["friction"]
        return result
    courses = [course(row,"first_riser_x_m") for row in rows]
    n_views = 3 if use_cf else 1
    policies = [VectorStairInputs(cfg_path,n,"cuda:0") for _ in range(n_views)]
    env = StairVectorEnv(courses,policies[0].cfg,USD,"cuda:0",
                         camera_factory=lambda cfg,count,dev:VectorStairDepth(count,cfg,dev))
    offsets = [None]
    if use_cf:
        for ix, edge in enumerate(("first_riser_x_m","opposite_x_m"),1):
            y = [spawn_course(ix*n+i,course(row,edge))[0] for i,row in enumerate(rows)]
            offsets.append(render_offsets(env.lanes_t, n, ix, y))
    for i,(c,row) in enumerate(zip(courses,rows)):
        first = (c.up_treads or c.down_treads)[0]
        mesh=env.stage.GetPrimAtPath(f"/World/Course{i}/{first}/geometry/mesh")
        material,_ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")
        props=UsdPhysics.MaterialAPI(material.GetPrim())
        friction=[props.GetStaticFrictionAttr().Get(),props.GetDynamicFrictionAttr().Get()]
        assert np.allclose(friction,row["friction"],atol=1e-5,rtol=0) and mesh.HasAPI(UsdPhysics.CollisionAPI)
        row["terrain"] = dict(collider=c.collider_geometry,first_visible_and_collidable_mesh=str(mesh.GetPath()),
            visible=UsdGeom.Imageable(mesh).ComputeVisibility()!="invisible", friction=friction, lane_y_m=float(env.lanes[i]))
        if not row["terrain"]["visible"]:
            raise ValueError("Collision terrain invisible to renderer")
    env.reset(reset_deltas=[r["reset_delta"] for r in rows])
    trace=EvaluationTrace(env, rows, archive_poses=external)
    state=env.state["root"].clone()
    state[:,1]-=env.lanes_t
    initial=arr(torch.cat((state,env.state["q"],env.state["dq"]),dim=1))
    for i,row in enumerate(rows):
        row.update(initial_state=initial[i].tolist(),initial_state_sha256=digest(initial[i]))
    with args.checkpoint.open("rb") as f:
        sha=file_digest(f,"sha256").hexdigest()
        if sha != args.sha256:
            raise ValueError("Weights changed")
        f.seek(0)
        weights=torch.load(f,map_location="cpu",weights_only=True)
    net=StairMeanPolicy().to("cuda:0").eval().requires_grad_(False)
    net.load_state_dict(weights["mean_policy"],strict=True)
    torch.set_num_threads(1)
    delay_mask=torch.tensor([r["delay_exposures"]>0 for r in rows],device="cuda:0")
    delays=[deque(maxlen=3) for _ in range(n_views)]
    modes=torch.tensor([MODES.index(r["mode"]) for r in rows],device="cuda:0")
    ids=torch.arange(n,device="cuda:0")
    actions, pixels = defaultdict(list), defaultdict(list)
    episode_rewards = [defaultdict(float) for _ in rows]
    def capture(world):
        if not world.active.any() or not policies[0].exposure_due(world.tick):
            return
        actions["exposure_tick"].append(world.tick)
        for ix,(pol,offset,buf) in enumerate(zip(policies,offsets,delays)):
            pose=world.state["torso_pose"].clone()
            if offset is not None:
                pose[:,1:3]+=offset
            axial,meta=world.camera.read(world.sim,pose)
            if ix==0:
                record_pixel_bounds(env,axial,meta,pixels)
            buf.append((world.tick,axial))
            old_tick,old=buf[0]
            delivered=torch.where(delay_mask[:,None,None],old,axial)
            _,frame=pol.capture(delivered,world.tick)
            label=("native","sham","swapped")[ix]
            actions[label+"_frame"].append(arr(frame).copy())
            if ix==0:
                actions["frame_source_tick"].append(np.where(arr(delay_mask),old_tick,world.tick))
    with torch.inference_mode():
        capture(env)
        for _ in range(max(round(c.horizon_s*50) for c in courses)):
            signals=env.observe()
            if external and not np.array_equal(arr(signals["command"])[env.active],
                    np.tile(operator_clock_command(env.tick), (int(env.active.sum()), 1))):
                raise ValueError("Active actor received a command outside the common operator clock")
            states=[pol.observe(env.tick,**signals) for pol in policies]
            body,depth=states[0]
            if any(not torch.equal(body,other[0]) for other in states[1:]):
                raise ValueError("Same-state counterfactual included different proprioception")
            actual=net(body,depth)
            if use_cf:
                cf=torch.stack((actual,net(body,torch.ones_like(depth)),net(body,states[2][1]),net(body,states[1][1])),dim=1)
                actual=cf[ids,modes]
                actions["counterfactual_actions"].append(arr(cf[:,:3]).copy())
                actions["sham_actions"].append(arr(cf[:,3]).copy())
            actions["policy_physics_tick"].append(env.tick)
            actions["command"].append(arr(signals["command"]).copy())
            actions["policy_active"].append(env.active.copy())
            actions["raw_action"].append(arr(actual).copy())
            for pol in policies:
                pol.record_actions(actual)
            result = env.advance(actual,after_substep=capture,trace=trace)
            for totals, step in zip(episode_rewards, result["reward_terms"]):
                for term, value in step.items():
                    totals[term] += float(value)
            if not env.active.any():
                break
    for i,row in enumerate(rows):
        row.update(end_tick=int(env.accepted_ticks[i]),outcome=env.terminations[i] or "collector_cut",
                   reward_terms=dict(episode_rewards[i]),base_return=sum(episode_rewards[i].values()),
                   support=env.trackers[i].report(), terminal_guard=env.trackers[i].forbidden_contact)
    trace.score_first_steps(courses, rows)
    arrays={k:np.asarray(v) for part in (trace.data,actions,pixels) for k,v in part.items()}
    if external:
        arrays.update(trace.accepted_physics())
    np.savez_compressed(args.output/"results.npz",**arrays)
    with (args.output/"results.npz").open("rb") as f:
        data_sha=file_digest(f,"sha256").hexdigest()
    if np.max(arrays["max_abs_world_y_minus_lane"])>=4.1:
        raise ValueError("A valid ray reached the nearest adjacent floor")
    doc=dict(block=args.block,checkpoint_sha256=sha,checkpoint_ppo_updates=weights["progress"]["ppo_updates"],
             results_sha256=data_sha,gait_rule_id=GAIT_RULE_ID,dt_s=.002,lanes=rows,landmark=LANDMARK,
             command_protocol=command_protocol(), operator_clock_forward_intervals=FORWARD_INTERVALS if external else None,
             surface_names=trace.surfaces, foot_surface_load_features=("normal_n","top_normal_n","top_normal_times_slip_n_m_s"),
             toe_landmarks_foot_local_m=arr(trace.toes),modes=MODES,
             isolation=dict(max_abs_valid_ray_world_y_minus_lane_m=float(arrays["max_abs_world_y_minus_lane"].max()),
                            nearest_neighbor_floor_edge_from_lane_center_m=4.1,
                            valid_stereo_pixels=int(arrays["valid"].sum())),
             actor_body_terms=["angular","gravity","command","q_rel","dq","previous_action"],
             slip_guard_env=os.environ.get("G1_STAIR_SAFE_FINISH"),guard_source=env.trackers[0].report()["gait_rule_id"],
             comparison="same corpus and initial pose for each policy; alternate render-only geometries use the current recipient pose")
    (args.output/"manifest.json").write_text(json.dumps(json_value(doc),indent=2,allow_nan=False)+"\n")
    print("FROZEN_BLOCK_SEALED",args.output,flush=True)


def main():
    from isaaclab.app import AppLauncher
    import traceback
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block",choices=("nominal0","nominal1","heldout10","heldout20","distance20"),required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.parent / f".{args.output.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = args.output / "manifest.json"
        if manifest.exists():
            record = json.loads(manifest.read_text())
            with (args.output / "results.npz").open("rb") as stream:
                raw_sha = file_digest(stream, "sha256").hexdigest()
            if (record["checkpoint_sha256"] != args.sha256 or record["block"] != args.block or
                    record["results_sha256"] != raw_sha or record.get("command_protocol","arrival-latched-v1") != command_protocol()):
                raise ValueError("The existing evaluation block has a different identity or checksum")
            return
        args.output.mkdir(exist_ok=False)
        app=AppLauncher(headless=True,enable_cameras=True,device="cuda:0").app
        try:
            execute(args,trial_grid(args.block))
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            app.close(wait_for_replicator=False,skip_cleanup=True)


if __name__=="__main__":
    main()
