"""Compare the paired material contact timelines in the downhill lane that lost its finish."""
import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_slip import DT, LoadedFootSlip
from simulation.isaaclab.stair_contact_motion import MATERIAL, rotation_wxyz


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def lane_trace(receipt, expected_receipt, expected_data, slot):
    if sha256(receipt) != expected_receipt:
        raise ValueError("Archived receipt changed")
    meta = json.loads(receipt.read_bytes())
    lane = meta["lanes"][slot]
    raw = receipt.parent / meta["dataset"]["path"]
    if sha256(raw) != expected_data or expected_data != meta["dataset"]["sha256"]:
        raise ValueError("Archived physics changed")
    with np.load(raw, allow_pickle=False) as z:
        physics = z["physics_slot"] == slot
        actions = z["action_slot"] == slot
        tick = z["physics_accepted_tick"][physics]
        contact = z["physics_foot_surface_load"][physics].sum(axis=2)
        vx = z["physics_torso_vel"][physics, 0]
        foot_v = z["physics_foot_vel"][physics, :, :2]
        cmd = z["action_command"][actions, 0]
        cmd_ticks = z["action_episode_tick"][actions]
    np.testing.assert_array_equal(tick, np.arange(1, 1 + lane["accepted_ticks"]))
    load, weighted = contact[:, :, 1], contact[:, :, 2]
    threshold = lane["support"]["support_threshold_n"]
    slip = LoadedFootSlip(MATERIAL)
    for t, normal, product in zip(tick, load, weighted):
        slip.observe(int(t), normal, product, threshold)
    if slip.witness != lane["support"]["slip_violation"]:
        raise ValueError("Slip replay differs from the archived verdict")
    speed = np.divide(weighted, load, out=np.zeros_like(load), where=load >= threshold)
    return dict(outcome=lane["outcome"], load=load, speed=speed, vx=vx, foot_v=foot_v,
                tick=tick, cmd=cmd, cmd_ticks=cmd_ticks, threshold=threshold, witness=slip.witness)


def touchdown_window(receipt, slot, foot, brake, threshold):
    """Follow the first top-contact material points through a full swing and its landing."""
    meta = json.loads(receipt.read_bytes())
    raw = receipt.parent / meta["dataset"]["path"]
    with np.load(raw, allow_pickle=False) as z:
        phys = z["physics_slot"] == slot
        loads = z["physics_foot_surface_load"][phys, foot, :, 1].sum(axis=1)
        poses = np.asarray(z["physics_foot_pose"][phys, foot], dtype=np.float64)
        # Find the next physical top contact after at least 40 ms without positive top load.
        touchdown = next(i for i in range(brake + 20, len(loads))
                         if loads[i] > 0 and np.all(loads[i-20:i] == 0))
        tick = touchdown + 1  # physics arrays start at accepted tick 1
        select = ((z["contact_slot"] == slot) & (z["contact_sensor_id"] == foot)
                  & (z["contact_accepted_tick"] == tick))
        rows = z["contact_points"][select]
        rows = rows[(rows[:, 0] > 0) & (rows[:, 6] >= .95)].astype(np.float64)
    np.testing.assert_allclose(loads[touchdown], rows[:,0].sum(), rtol=1e-6)
    rotation = rotation_wxyz(poses[:, 3:])
    material = (rows[:, 1:4] - poses[touchdown, :3]) @ rotation[touchdown]
    timeline = []
    for i in range(touchdown - 3, min(touchdown + 9, len(poses))):
        points = material @ rotation[i].T + poses[i, :3]
        previous = material @ rotation[i-1].T + poses[i-1, :3]
        speed = np.linalg.norm(points[:, :2] - previous[:, :2], axis=1) / DT
        timeline.append(dict(relative_ms=round(1000 * DT * (i-touchdown)), normal_load_n=float(loads[i]),
                             tracked_patch_horizontal_speed_m_s=float(np.average(speed, weights=rows[:,0]))))
    return dict(first_top_contact_tick=tick, first_loaded_after_touchdown_tick=1+touchdown+
                int(np.flatnonzero(loads[touchdown:] >= threshold)[0]), contact_points=len(rows), samples=timeline)


def describe(trace, brake, end, foot, burst_start):
    def values_at(t):
        i = t - 1
        action_i = np.searchsorted(trace["cmd_ticks"], t - 1, side="right") - 1
        return dict(tick=t, applied_forward_command_m_s=float(trace["cmd"][action_i]),
                    torso_vx_m_s=float(trace["vx"][i]), top_load_n=trace["load"][i].tolist(),
                    loaded_material_speed_m_s=trace["speed"][i].tolist(),
                    foot_link_horizontal_speed_m_s=np.linalg.norm(trace["foot_v"][i], axis=1).tolist())
    ticks = trace["tick"]
    final_burst = (ticks >= burst_start) & (ticks <= end)
    after_command = (ticks > brake) & (ticks <= end)
    previous = (ticks > 2 * brake - end) & (ticks <= brake)
    return dict(outcome=trace["outcome"], slip_witness=trace["witness"],
                threshold_n=trace["threshold"], samples=[values_at(t) for t in (brake, brake+1, burst_start-1, burst_start, end)],
                same_ticks_burst_material_path_mm=1000 * DT * float(trace["speed"][final_burst, foot].sum()),
                before_brake_loaded_path_mm_by_foot=(1000*DT*trace["speed"][previous].sum(axis=0)).tolist(),
                after_brake_loaded_path_mm_by_foot=(1000*DT*trace["speed"][after_command].sum(axis=0)).tolist())


def compare(path):
    pair = json.loads(path.read_text())
    slot = 31
    arms = [lane_trace(Path(receipt), h, d, slot) for receipt, h, d in
            zip(pair["receipts"], pair["receipts_sha256"], pair["datasets_sha256"], strict=True)]
    before, after = arms
    take = min(len(before["cmd"]), len(after["cmd"]))
    np.testing.assert_array_equal(before["cmd_ticks"][:take], after["cmd_ticks"][:take])
    first = np.flatnonzero(before["cmd"][:take] != after["cmd"][:take])[0]
    brake = int(after["cmd_ticks"][first])
    witness = after["witness"]
    end = witness["accepted_tick"]
    burst = end - witness["contiguous_ticks"] + 1
    foot = ("left", "right").index(witness["foot"])
    np.testing.assert_array_equal(before["load"][:brake], after["load"][:brake])
    windows = {name: touchdown_window(Path(receipt), slot, foot, brake, arm["threshold"])
               for name, receipt, arm in zip(("legacy", "braking"), pair["receipts"], arms, strict=True)}
    return dict(next_left_touchdown=windows, slot=slot, course=pair["lanes"][slot]["course"], sha256=pair["datasets_sha256"],
                first_changed_command_tick=brake, elapsed_to_violation_s=(end-brake)*DT,
                time_unit_s=DT, final_burst_ticks=[burst, end],
                arms={name: describe(arm, brake, end, foot, burst) for name,arm in zip(("legacy","braking"),arms)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paired_json", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(compare(args.paired_json), indent=2) + "\n")
