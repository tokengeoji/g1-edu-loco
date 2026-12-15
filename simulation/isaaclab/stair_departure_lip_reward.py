# Author: Codex (IIC)
"""Replay the calibrated tread-side impulse cost on the downhill departure edge."""

import json

import numpy as np

from simulation.isaaclab.stair_contacts import FOOT_NAMES, MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_course import MIN_SUPPORT_BODYWEIGHT, PHYSICS_DT, WEIGHTS
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_first_contact import analyze as verify_stair_contacts
from simulation.isaaclab.stair_safe_step_archive import point_in_foot_frame


FEATURE = "descent_departure_lip_side_impulse_v1"


def departure_lip_points(course, edge, surfaces, sensor_ids, surface_ids, points):
    """Select positive sole contacts on the outward face of the descent start platform."""
    if course != "down" or "iic_upper_approach" not in surfaces:
        return np.zeros(len(points), dtype=bool)
    return ((sensor_ids >= 0) & (sensor_ids < len(FOOT_NAMES))
            & (surface_ids == surfaces.index("iic_upper_approach")) & (points[:, 0] > 0)
            & (points[:, 6] < MIN_TOP_NORMAL_Z) & (points[:, 4] > np.abs(points[:, 5]))
            & (np.abs(points[:, 1] - edge) <= .02))


def rear_departure_witness(lane, foot_pose):
    """Locate an outward departure-face impact in the contacting foot's own coordinate frame."""
    guard = lane["support"].get("forbidden_contact")
    if (lane["course"] != "down" or lane["outcome"] != "foot_side_collision" or not guard
            or guard["surface"] != "iic_upper_approach" or guard["link"] not in FOOT_NAMES):
        return None
    normal = guard["normal_w"]
    point = np.asarray(guard["point_w"], dtype=float)
    edge = lane["course_geometry"]["geometry"]["start_x_m"]
    if abs(point[0] - edge) > .02 or normal[2] >= MIN_TOP_NORMAL_Z or normal[0] <= abs(normal[1]):
        return None
    pose = foot_pose[FOOT_NAMES.index(guard["link"])]
    local = point_in_foot_frame(point, pose)
    return dict(link=guard["link"], foot_local_contact_m=local.tolist(), rear=bool(local[0] < 0.))


def analyze_rear_departure_cost(receipt):
    """Apply one additional hazard charge to a measured rear-foot impact on the downhill departure face."""
    raw_contacts = verify_stair_contacts(receipt)
    record = json.loads(receipt.read_text())
    dataset = receipt.parent / record["dataset"]["path"]
    with np.load(dataset, allow_pickle=False) as archive:
        slots, ticks, poses = (archive["physics_" + k] for k in ("slot", "accepted_tick", "foot_pose"))
        action_slots, starts, ends = (archive["action_" + k] for k in ("slot", "episode_tick", "accepted_tick"))
        hazard = archive["action_reward_terms"][:, record["reward_names"].index("hazard")]
    events = []
    for lane, contact in zip(record["lanes"], raw_contacts, strict=True):
        slot, end = lane["slot"], lane["accepted_ticks"]
        if slot != contact["slot"]:
            raise ValueError("Course contact belongs to a different lane")
        witness = None
        if lane["outcome"] == "foot_side_collision" and lane["course"] == "down":
            rows = np.flatnonzero((slots == slot) & (ticks == end))
            if len(rows) != 1:
                raise ValueError("Missing the physical foot pose at the verified contact")
            witness = rear_departure_witness(lane, poses[rows[0]])
        qualifies = witness is not None and witness["rear"]
        if qualifies:
            action = (action_slots == slot) & (starts < end) & (end <= ends)
            if action.sum() != 1 or hazard[action].item() != WEIGHTS["hazard"]:
                raise ValueError("Rear-foot strike does not map to the original terminal hazard charge")
        events.append(dict(slot=slot, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                           outcome=lane["outcome"], contact=witness, credit_tick=end if qualifies else None,
                           reward_delta=WEIGHTS["hazard"] if qualifies else 0.))
    return dict(reward_feature="rear_departure_impact_cost", archive_sha256=file_sha256(receipt),
                dataset_sha256=record["dataset"]["sha256"], checkpoint_sha256=record["checkpoint_sha256"],
                nonzero_episodes=sum(e["reward_delta"] < 0 for e in events),
                total_reward_delta=sum(e["reward_delta"] for e in events), lanes=events)


def analyze_departure_impulses(receipt):
    """Verify every action's original cost before computing the disjoint additional cost."""
    record = json.loads(receipt.read_text())
    raw = receipt.parent / record["dataset"]["path"]
    if (record["status"] != "recorded" or file_sha256(raw) != record["dataset"]["sha256"]
            or record["physics_dt_s"] != PHYSICS_DT
            or record["terrain_sensor_links"][:2] != list(FOOT_NAMES)):
        raise ValueError("Unverified contact archive or unexpected foot sensors/physics clock")
    keys = ("contact_slot", "contact_accepted_tick", "contact_sensor_id", "contact_surface_id",
            "contact_points", "physics_slot", "physics_accepted_tick", "physics_foot_surface_load",
            "action_slot", "action_episode_tick", "action_accepted_tick", "action_reward_terms",
            "action_reward_term_present")
    with np.load(raw, allow_pickle=False) as saved:
        data = {key: saved[key] for key in keys}
    surfaces = record["surface_names"]
    side_col = record["reward_names"].index("side_impulse_bws")
    tread_ids = [i for i, name in enumerate(surfaces) if name.startswith(("iic_tread_", "iic_down_tread_"))]
    events = []
    max_action_error = 0.
    for lane in record["lanes"]:
        slot = lane["slot"]
        cfg = lane["course_geometry"]
        geometry = cfg["geometry"]
        going = geometry["going_m"]
        if lane.get("going_m", going) != going:
            raise ValueError("Lane tread depth disagrees with its recorded scene")
        coefficient = cfg["reward_weights"]["side_impulse_bws"]
        weight_n = lane["support"]["support_threshold_n"] / MIN_SUPPORT_BODYWEIGHT
        if (coefficient != WEIGHTS["side_impulse_bws"] or cfg["foot_top_min_normal_z"] != MIN_TOP_NORMAL_Z
                or not np.isfinite(weight_n) or weight_n <= 0):
            raise ValueError("Unexpected side-impulse weight or contact normalization")
        k = coefficient * PHYSICS_DT / weight_n
        grab = data["contact_slot"] == slot
        ticks = data["contact_accepted_tick"][grab]
        sensors = data["contact_sensor_id"][grab]
        surface_ids = data["contact_surface_id"][grab]
        points = data["contact_points"][grab]
        take = data["physics_slot"] == slot
        phys = data["physics_accepted_tick"][take]
        loads = data["physics_foot_surface_load"][take]
        if len(phys) != lane["accepted_ticks"] or not np.array_equal(phys, np.arange(1, len(phys) + 1)):
            raise ValueError("Missing accepted physics ticks")
        foot = (sensors >= 0) & (sensors < len(FOOT_NAMES)) & (points[:, 0] > 0)
        ticks = ticks[foot]
        sensors = sensors[foot]
        surface_ids = surface_ids[foot]
        points = points[foot]
        if (np.any(ticks < 1) or np.any(ticks > len(phys)) or np.any(surface_ids < 0)
                or np.any(surface_ids >= len(surfaces)) or not np.isfinite(points).all()):
            raise ValueError("Invalid accepted contact point")
        top = points[:, 6] >= MIN_TOP_NORMAL_Z
        # Reconcile both normal and top loads on every foot, surface and physics tick;
        # the archive stores per-foot loads as float32.
        force = np.zeros(loads.shape[:-1], dtype=np.float64)
        np.add.at(force, (ticks - 1, sensors, surface_ids), points[:, 0])
        np.testing.assert_allclose(force, loads[..., 0], rtol=2e-6, atol=1e-6)
        force.fill(0)
        np.add.at(force, (ticks[top] - 1, sensors[top], surface_ids[top]), points[top, 0])
        np.testing.assert_allclose(force, loads[..., 1], rtol=2e-6, atol=1e-6)
        tread_side = ~top & np.isin(surface_ids, tread_ids)
        actions = data["action_slot"] == slot
        start = data["action_episode_tick"][actions]
        end = data["action_accepted_tick"][actions]
        src = np.searchsorted(start, ticks - 1, side="right") - 1
        if np.any(src < 0) or np.any(ticks > end[src]) or np.any(np.diff(start) <= 0):
            raise ValueError("Raw contact has no unique generating action")
        base = np.bincount(src[tread_side], weights=points[tread_side, 0] * np.float64(k), minlength=len(end))
        present = data["action_reward_term_present"][actions, side_col]
        archived = np.where(present, data["action_reward_terms"][actions, side_col], 0.)
        np.testing.assert_allclose(base, archived, rtol=2e-6, atol=1e-8)
        max_action_error = max(max_action_error, float(np.max(abs(base - archived), initial=0)))
        edge = geometry["start_x_m"]
        lip = departure_lip_points(lane["course"], edge, surfaces, sensors, surface_ids, points)
        unique = np.unique(ticks[lip])
        if len(unique) and (len(unique) != 1 or unique[0] != lane["accepted_ticks"]
                            or lane["outcome"] not in ("foot_side_collision", "body_collision")
                            or np.any(lip & tread_side)):
            raise ValueError("Lip impulse must belong to the guarded terminal tick and a distinct surface")
        normal = float(points[lip, 0].sum(dtype=np.float64))
        events.append(dict(slot=slot, course=lane["course"], rise_m=lane["rise_m"], going_m=going,
                           outcome=lane["outcome"], credit_tick=int(unique[0]) if len(unique) else None,
                           contact_points=int(lip.sum()), normal_n=normal, bodyweight_n=weight_n,
                           original_action_cost=float(archived[src[lip][0]]) if len(unique) else None,
                           reward_delta=k * normal))
    return dict(reward_feature=FEATURE, archive_sha256=file_sha256(receipt),
                dataset_sha256=record["dataset"]["sha256"], checkpoint_sha256=record["checkpoint_sha256"],
                original_action_terms_checked=len(data["action_slot"]), raw_contact_points_checked=len(data["contact_points"]),
                original_action_term_max_abs_error=max_action_error, sampled_episodes=len(events),
                nonzero_episodes=sum(row["reward_delta"] != 0 for row in events),
                total_reward_delta=sum(row["reward_delta"] for row in events), lanes=events)
