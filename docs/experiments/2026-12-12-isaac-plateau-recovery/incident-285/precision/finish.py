"""Locate each qualifying tread and bilateral stop in the recorded course frame."""

import json
from pathlib import Path

import numpy as np
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_episode_analysis import _verify_finish


def evidence(receipt):
    archive = json.loads(receipt.read_bytes())
    results = []
    winners = [r for r in archive["lanes"] if r["outcome"] == "complete"]
    if not winners:
        return results
    with np.load(receipt.parent / archive["dataset"]["path"], allow_pickle=False) as z:
        data = {
            f: z[f]
            for f in (
                "physics_slot",
                "physics_accepted_tick",
                "physics_foot_pose",
                "physics_torso_pose",
                "physics_torso_vel",
                "physics_foot_surface_load",
                "physics_action_tick",
                "physics_forbidden_normal_n",
                "physics_route_exit",
                "physics_nonfoot_upward_load_by_link",
                "contact_slot",
                "contact_accepted_tick",
                "contact_points",
                "contact_surface_id",
                "contact_sensor_id",
                "action_slot",
                "action_episode_tick",
                "action_command",
            )
        }
    surface_names = archive["surface_names"]
    for r in winners:
        sid = r["slot"]
        phys = {k[8:]: v[data["physics_slot"] == sid] for k, v in data.items() if k.startswith("physics_")}
        act = {k[7:]: v[data["action_slot"] == sid] for k, v in data.items() if k.startswith("action_")}
        result = _verify_finish(
            r, phys, act, surface_names, r["lane_world_y_m"], expected_rule_id=archive["gait_rule_id"]
        )
        c = {k[8:]: v[data["contact_slot"] == sid] for k, v in data.items() if k.startswith("contact_")}
        shift = np.array([0, r["lane_world_y_m"], 0.0])

        def centroid(t, foot, name):
            p = c["points"]
            mask = (
                (c["accepted_tick"] == t)
                & (c["sensor_id"] == foot)
                & (c["surface_id"] == surface_names.index(name))
                & (p[:, 0] > 0)
                & (p[:, 6] >= MIN_TOP_NORMAL_Z)
            )
            points = p[mask].astype(float)
            if len(points) == 0:
                raise ValueError(f"Missing qualifying contact in slot {sid}, {name}, tick {t}, foot {foot}")
            return dict(
                tick=int(t),
                foot=("left", "right")[foot],
                surface=name,
                contact_force_weighted_local_xyz_m=np.average(
                    points[:, 1:4] - shift, weights=points[:, 0], axis=0
                ).tolist(),
                foot_link_local_xyz_m=(phys["foot_pose"][t - 1, foot, :3] - shift).tolist(),
                normal_n=float(points[:, 0].sum()),
            )

        supports = []
        for direction in ("ascent", "descent"):
            ticks = result["ordered_support"][direction + "_support_ticks"]
            for step, feet in enumerate(ticks):
                if not any(feet):
                    continue
                tick, foot = min((t, f) for f, t in enumerate(feet) if t)
                prefix = (
                    "iic_down_tread_"
                    if direction == "descent" and r["course"] == "continuous"
                    else "iic_tread_"
                )
                supports.append(dict(direction=direction, **centroid(tick, foot, prefix + str(step + 1))))
        stop = {k: v for k, v in result.items() if k != "ordered_support"}
        stop["first_torso_local_xyz_m"] = (phys["torso_pose"][-500, :3] - shift).tolist()
        stop["last_torso_local_xyz_m"] = (phys["torso_pose"][-1, :3] - shift).tolist()
        stop["final_bilateral_contacts"] = [centroid(r["accepted_ticks"], f, "iic_landing") for f in (0, 1)]
        results.append(
            dict(
                slot=sid,
                course=r["course"],
                rise_m=r["rise_m"],
                going_m=r["going_m"],
                support=supports,
                stop=stop,
            )
        )
    return results
