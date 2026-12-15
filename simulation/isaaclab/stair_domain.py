# Author: Codex (IIC)
"""Reproducible per-lane physics factors for the parallel Stair trainer."""
import math
import os

import numpy as np
import torch

from simulation.isaaclab.stair_lane_layout import lane_elevation, lane_layout
from simulation.isaaclab.stair_signal_config import canonical_profile


PROFILES = ("off", "terrain-friction-v1", "link-mass-v1", "link-com-v1", "pd-gains-v1",
            "entry-pose-v1", "lateral-push-v1")
WITNESS = "/World/StairFrictionReadback"


def domain_profile():
    return canonical_profile(os.environ.get("G1_STAIR_DOMAIN_PROFILE", "off"), "off", PROFILES[1:])


def sample(profile, seed, rollout, count, links, *, lane_episodes=None):
    """Separate RNG by physical lane and factor, including with a larger cohort."""
    profile = canonical_profile(profile, "off", PROFILES[1:])
    factors = profile.split(",")
    if len(factors) > 1:
        combined = [{} for _ in range(count)]
        for factor in factors:
            for row, draws in zip(combined, sample(factor, seed, rollout, count, links, lane_episodes=lane_episodes), strict=True):
                row.update(draws)
        return combined
    values = []
    lanes = ((slot, 0) for slot in range(count)) if lane_episodes is None else lane_episodes
    for slot, episode in lanes:
        sequence = [seed, rollout, int(slot), PROFILES.index(profile)]
        if episode:
            sequence.append(int(episode))
        rng = np.random.default_rng(np.random.SeedSequence(sequence))
        if profile == "terrain-friction-v1":
            value = {"terrain_mu": float(rng.uniform(.6, 1.2))}
        elif profile == "link-mass-v1":
            value = {"link_mass_scale": rng.uniform(.9, 1.1, links).tolist()}
        elif profile == "link-com-v1":
            # Scale the CAD link-origin-to-CoM vector; a zero offset stays on the link origin.
            value = {"link_com_offset_scale": rng.uniform(.9, 1.1, (links, 3)).tolist()}
        elif profile == "pd-gains-v1":
            value = {"kp_scale": rng.uniform(.9, 1.1, 29).tolist(), "kd_scale": rng.uniform(.9, 1.1, 29).tolist()}
        elif profile == "entry-pose-v1":
            value = {"y_m": float(rng.uniform(-.1, .1)), "yaw_rad": float(rng.uniform(-math.pi/18, math.pi/18))}
        elif profile == "lateral-push-v1":
            # One 0.10 s horizontal disturbance on roughly one in five lanes, during commanded motion.
            tick = int(rng.integers(525, 901)) if rng.random() < .2 else None
            value = {"start_tick": tick, "duration_ticks": 50, "force_y_n": float(rng.choice([-1,1])*rng.uniform(8,16))}
        else:
            raise ValueError(f"A concrete training factor is required, got {profile!r}")
        values.append(value)
    return values


def prepare_friction(stage, layouts):
    """Use one physics material per lane, including its off-course kinematic readback shape."""
    from pxr import UsdGeom, UsdPhysics, UsdShade
    import isaaclab.sim as sim
    from isaaclab.sim.utils import bind_physics_material

    UsdGeom.Xform.Define(stage, WITNESS)
    materials = []
    for slot, (lane_y, paths) in enumerate(layouts):
        mesh = stage.GetPrimAtPath(next(iter(paths.values())))
        mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")
        path = str(mat.GetPath())
        robot_free_path = f"{WITNESS}/lane_{slot:03d}"
        cfg = sim.CuboidCfg(size=(.02,.02,.02), visible=False, collision_props=sim.CollisionPropertiesCfg(),
                            rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                            physics_material=None)
        cfg.func(robot_free_path, cfg, translation=(-40., lane_y, 3. + lane_elevation(slot, lane_layout())))
        for shape in (*paths.values(), robot_free_path + "/geometry/mesh"):
            bind_physics_material(shape, path, stage=stage)
            actual, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(shape)).ComputeBoundMaterial("physics")
            if actual.GetPath() != mat.GetPath():
                raise RuntimeError(f"Unexpected bound friction material on {shape}")
        materials.append(UsdPhysics.MaterialAPI(mat.GetPrim()))
    return materials


class StairDomain:
    def __init__(self, env, profile, materials):
        self.env = env
        self.profile = canonical_profile(profile, "off", PROFILES[1:])
        self.factors = self.profile.split(",")
        self.view = env.view
        self.indices = env.indices.cpu()
        self.mass = self.view.get_masses().clone()
        self.inertia = self.view.get_inertias().clone()
        self.com = self.view.get_coms().clone()
        self.kp, self.kd = env.joints.kp.clone(), env.joints.kd.clone()
        self.materials = materials
        self.witness = None
        if materials:
            self.witness = env.sim.physics_sim_view.create_rigid_body_view(f"{WITNESS}/lane_*")
            if self.witness.count != env.count or list(self.witness.prim_paths) != [
                    f"{WITNESS}/lane_{i:03d}" for i in range(env.count)]:
                raise RuntimeError("Friction readback paths do not match physical lanes")
            self.nominal_mu = self.witness.get_material_properties().clone()
        self.active = False
        self.pushes = {}
        self.push_start = torch.zeros(env.count, dtype=torch.long, device=env.device)
        self.push_forces = torch.zeros((env.count, self.mass.shape[1], 3), device=env.device)
        self.push_y = torch.zeros(env.count, device=env.device)

    def reset(self, identity, deltas):
        """Restore nominal physics for evaluation as well as after interrupted collections."""
        if identity is None and not self.active:
            return deltas, None
        sampled = [] if identity is None else sample(self.profile, *identity, self.env.count, self.mass.shape[1])
        from simulation.isaaclab.stair_straight_exposure import MODE, balance_entry_pose, exposure_profile
        balanced = bool(sampled) and "entry-pose-v1" in self.factors and exposure_profile() == MODE
        if balanced:
            balance_entry_pose(sampled, *identity)
        self.identity = identity
        self.episodes = np.zeros(self.env.count, dtype=np.int64)
        self.active = bool(sampled)
        self.pushes = {}
        receipt = dict(profile=self.profile if sampled else "nominal", identity=identity, samples=sampled,
                       body_order=list(self.env.robot.body_names), joint_order=list(self.env.joints.names),
                       readback={}, applied_push_ticks=[0]*self.env.count)
        if balanced:
            receipt["entry_pose_sign_profile"] = MODE
        if "terrain-friction-v1" in self.factors:
            expected = self.nominal_mu.clone()
            if sampled:
                mus = expected.new_tensor([s["terrain_mu"] for s in sampled])
                expected[:, 0, 0] = expected[:, 0, 1] = mus
            for mat, (static, dynamic) in zip(self.materials, expected[:,0,:2].tolist(), strict=True):
                mat.GetStaticFrictionAttr().Set(static)
                mat.GetDynamicFrictionAttr().Set(dynamic)
            self.env.sim.forward()
            actual = self.witness.get_material_properties()
            torch.testing.assert_close(actual, expected, rtol=0., atol=1e-6)
            receipt["readback"]["bound_terrain_material_static_dynamic"] = actual[:,0,:2].tolist()
        if "link-mass-v1" in self.factors:
            scales = self.mass.new_tensor([s["link_mass_scale"] for s in sampled]) if sampled else 1.
            mass = self.mass * scales
            inertia = self.inertia * (scales[..., None] if sampled else 1.)
            self.view.set_masses(mass.contiguous(), self.indices)
            self.view.set_inertias(inertia.contiguous(), self.indices)
            actual = self.view.get_masses()
            torch.testing.assert_close(actual, mass, rtol=1e-6, atol=1e-8)
            torch.testing.assert_close(self.view.get_inertias(), inertia, rtol=1e-6, atol=1e-8)
            self.env.all_masses = actual.sum(dim=1).cpu().numpy()
            receipt["readback"]["link_mass_kg"] = actual.tolist()
            receipt["readback"]["max_inertia_error_kg_m2"] = float((self.view.get_inertias()-inertia).abs().max())
        if "link-com-v1" in self.factors:
            com = self.com.clone()
            if sampled:
                com[...,:3] *= com.new_tensor([s["link_com_offset_scale"] for s in sampled])
            self.view.set_coms(com.contiguous(), self.indices)
            actual = self.view.get_coms()
            torch.testing.assert_close(actual, com, rtol=1e-6, atol=1e-7)
            receipt["readback"]["link_com_xyz_m"] = actual[..., :3].tolist()
        if "pd-gains-v1" in self.factors:
            joint = self.env.joints
            joint.kp = self.kp * self.kp.new_tensor([s["kp_scale"] for s in sampled]) if sampled else self.kp
            joint.kd = self.kd * self.kd.new_tensor([s["kd_scale"] for s in sampled]) if sampled else self.kd
            receipt["readback"].update(explicit_kp=joint.kp.tolist(), explicit_kd=joint.kd.tolist())
        if "entry-pose-v1" in self.factors and sampled:
            source = deltas if deltas is not None else [dict(x_m=0., y_m=0., yaw_rad=0.)]*self.env.count
            deltas = [dict(x_m=d["x_m"], y_m=d["y_m"]+s["y_m"], yaw_rad=d["yaw_rad"]+s["yaw_rad"])
                      for d, s in zip(source, sampled, strict=True)]
        if "lateral-push-v1" in self.factors:
            self._push_plan(self.env.indices, sampled)
            for slot, row in enumerate(sampled):
                if row["start_tick"] is None:
                    continue
                for tick in range(row["start_tick"], row["start_tick"] + row["duration_ticks"]):
                    self.pushes.setdefault(tick, []).append((slot, row["force_y_n"]))
        self.receipt = receipt
        return deltas, receipt

    def _push_plan(self, ids, rows):
        if not rows:
            self.push_y[ids] = 0.
            return
        self.push_start[ids] = self.push_start.new_tensor([s["start_tick"] or 0 for s in rows])
        self.push_y[ids] = self.push_y.new_tensor([s["force_y_n"] if s["start_tick"] else 0. for s in rows])

    def reset_lanes(self, slots):
        """Draw each new episode independently and write PhysX properties only for those rows."""
        if not self.active:
            return None
        self.episodes[slots] += 1
        rows = sample(self.profile, *self.identity, len(slots), self.mass.shape[1],
                      lane_episodes=list(zip(slots, self.episodes[slots])))
        host_ids = self.indices[slots]
        ids = host_ids.to(self.env.device)
        if "terrain-friction-v1" in self.factors:
            for lane, row in zip(slots, rows):
                mat = self.materials[lane]
                mat.GetStaticFrictionAttr().Set(row["terrain_mu"])
                mat.GetDynamicFrictionAttr().Set(row["terrain_mu"])
            self.env.sim.forward()
        # These PhysX setters index a full-sized source buffer with host lane IDs.
        if "link-mass-v1" in self.factors:
            scales = self.mass.new_tensor([s["link_mass_scale"] for s in rows])
            mass, inertia = self.mass.clone(), self.inertia.clone()
            mass[host_ids] *= scales
            inertia[host_ids] *= scales[..., None]
            self.view.set_masses(mass, host_ids)
            self.view.set_inertias(inertia, host_ids)
            self.env.all_masses[slots] = mass[host_ids].sum(dim=1).cpu().numpy()
        if "link-com-v1" in self.factors:
            com = self.com.clone()
            com[host_ids, :, :3] *= com.new_tensor([s["link_com_offset_scale"] for s in rows])
            self.view.set_coms(com, host_ids)
        if "pd-gains-v1" in self.factors:
            self.env.joints.kp[ids] = self.kp * self.kp.new_tensor([s["kp_scale"] for s in rows])
            self.env.joints.kd[ids] = self.kd * self.kd.new_tensor([s["kd_scale"] for s in rows])
        if "lateral-push-v1" in self.factors:
            self._push_plan(ids, rows)
        if "entry-pose-v1" in self.factors:
            return self.kp.new_tensor([[s["y_m"], s["yaw_rad"]] for s in rows])
        return None

    def push_lanes(self, age_ticks, active):
        """Apply the existing 50-tick disturbance against each lane's episode clock."""
        if "lateral-push-v1" in self.factors and self.active:
            local = age_ticks - self.push_start
            self.push_forces[:, self.env.torso, 1] = torch.where(active & (local >= 0) & (local < 50),
                                                                 self.push_y, 0.)
            self.view.apply_forces_and_torques_at_position(self.push_forces, None, None, self.env.indices, True)

    def push(self, tick):
        if tick not in self.pushes:
            return
        env = self.env
        forces = env.state["q"].new_zeros(env.count, self.mass.shape[1], 3)
        for lane, y_n in self.pushes[tick]:
            if env.active[lane]:
                forces[lane, env.torso, 1] = y_n
                self.receipt["applied_push_ticks"][lane] += 1
        self.view.apply_forces_and_torques_at_position(forces, None, None, env.indices, True)
