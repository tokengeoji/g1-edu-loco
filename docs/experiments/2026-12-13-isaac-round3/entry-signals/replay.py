"""Measure training-only signal eligibility on a fixed, previously strict native panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_contact_curriculum import FirstAscentLipResponse
from simulation.isaaclab.stair_course import Contact, Course, CourseTracker, MAX_SUPPORT_SLIP, SUPPORT_STEPS
from simulation.isaaclab.stair_dense_audit import digest
from simulation.isaaclab.stair_dense_signals import CLEARANCE, DenseSignal, edge_table, sole_spheres
from simulation.isaaclab.stair_first_landing import FirstTreadPlacement


def score(panel, sole_file):
    listed = json.loads(panel.read_text())
    receipt = Path(listed["receipt"])
    meta = json.loads(receipt.read_text())
    raw = receipt.parent / meta["dataset"]["path"]
    assert digest(receipt) == listed["receipt_sha256"] and digest(raw) == meta["dataset"]["sha256"]
    names = meta["surface_names"]
    shapes = [[(np.asarray(s["linear"]), np.asarray(s["shift"]), s["radius_or_halfsize"], s["kind"] == "Sphere")
               for s in foot] for foot in json.loads(sole_file.read_text())["feet"].values()]
    listed_cases = {r["slot"]: r for r in listed["records"]}
    cases, results = [], []
    required = ("physics_accepted_tick", "physics_foot_pose", "physics_foot_surface_load", "physics_slot",
                "contact_slot", "contact_sensor_id", "contact_accepted_tick", "contact_surface_id", "contact_points")
    with np.load(raw, allow_pickle=False) as archive:
        data = {k: archive[k] for k in required}
    for lane in meta["lanes"]:
        slot = lane["slot"]
        course = Course(lane["course"], lane["rise_m"], going_m=lane["going_m"], safe_finish=True)
        t = CourseTracker(course, lane["support"]["support_threshold_n"] / (.1 * 9.81), ((0, 1), (2, 3)))
        p = data["physics_slot"] == slot
        pose = data["physics_foot_pose"][p]
        ticks = data["physics_accepted_tick"][p]
        assert np.array_equal(ticks, np.arange(1, len(pose) + 1))
        before = np.concatenate(([lane["initial_state"]["foot_pose"]], pose[:-1]))
        loads = data["physics_foot_surface_load"][p]
        clearance = DenseSignal(CLEARANCE, edge_table([course]), sole_spheres(shapes)).costs(
            before, pose, loads[..., 1].sum(axis=2), np.full(len(ticks), t.threshold),
            np.zeros(len(ticks)), np.zeros((len(ticks), 3)))
        mask = data["contact_slot"] == slot
        ct = data["contact_accepted_tick"][mask]
        columns = [data[k][mask] for k in ("contact_sensor_id", "contact_surface_id", "contact_points")]
        sensor, surf, point = columns
        first = names.index("iic_tread_1")
        first_contact = ct[(surf == first) & (point[:, 0] > 0)]
        first_tick = int(first_contact.min()) if len(first_contact) else None
        placement = FirstTreadPlacement([course], shapes)
        est = lane["support"]["ascent_support_times_s"]
        first_stable = [round(s/.002) for s in est[0] if s is not None] if est else []
        bonus = 0.
        if first_stable:
            until = min(first_stable)
            witness = lane["support"]["forbidden_contact"]
            guard_tick = witness["accepted_tick"] if witness else len(ticks) + 1
            skip = (point[:, 0] > 0) & ~np.isin(surf, [first, names.index(course.approach_name)])
            if (ct[skip] <= until).any() or guard_tick <= until:
                placement.finished[0] = True
            force, speed_force = loads[:, :, first, 1], loads[:, :, first, 2]
            for i in range(until):
                good = (force[i] >= t.threshold) & (speed_force[i] <= MAX_SUPPORT_SLIP * force[i])
                t.tick = i + 1
                t.up.update(np.vstack((good, np.zeros((course.steps-1,2),dtype=bool))), t.tick)
                if not placement.finished[0]:
                    bonus += placement.reward(0, t, pose[i], ())
            assert t.up.levels == 1 and int(t.up.arrived[0][t.up.arrived[0] > 0].min()) == until
        results.append(dict(slot=slot, course=course.kind, rise_m=course.rise_m, going_m=course.going_m,
                            first_stable_tick=min(first_stable, default=None), heel_bonus=bonus,
                            swing_cost=float(clearance.sum()), swing_cost_nonzero_ticks=int(np.count_nonzero(clearance)),
                            swing_cost_before_first_contact=float(clearance[ticks < (first_tick or len(ticks)+1)].sum())))
        if slot not in listed_cases:
            continue
        terminal = listed_cases[slot]
        hit_tick = terminal["tick"]
        selected = (ct == hit_tick) & (point[:, 0] > 0.)
        side = selected & (sensor < 2) & (point[:, 6] < .95)
        contacts = [Contact(names[surf[i]], int(sensor[i]), float(point[i,0]), 0., False,
                            point[i,1:4], point[i,4:7]) for i in np.flatnonzero(side)]
        t.up.levels = sum(any(s is not None and round(s/.002) < hit_tick for s in row) for row in est)
        guard = FirstAscentLipResponse(hit_tick + 100, t)
        eligible_geometry = all(guard.eligible_side(c) for c in contacts)
        assert contacts
        ok, cause = guard.observe_tick(hit_tick, contacts, bool((selected & (sensor >= 2)).any()), None, None)
        cases.append(dict(slot=slot, type=terminal["type"], prestrike_ascent_levels=t.up.levels,
                          geometry_eligible=eligible_geometry, first_tick_horizontal_impulse_ns=guard.side_impulse_ns,
                          defer_at_strike=ok, termination_if_hard=cause, positive_points=len(contacts)))
    return dict(receipt=str(receipt), receipt_sha256=listed["receipt_sha256"], dataset_sha256=meta["dataset"]["sha256"],
                sole_sha256=digest(sole_file), impulse_budget_ns=FirstAscentLipResponse.impulse_budget_ns,
                trials=len(results), historical_first_tread_strikes=len(cases),
                geometry_eligible=sum(r["geometry_eligible"] for r in cases), deferred=sum(r["defer_at_strike"] for r in cases),
                first_stable_ascent_cases=sum(r["first_stable_tick"] is not None for r in results),
                lanes_earning_heel_bonus=sum(r["heel_bonus"] > 0. for r in results),
                lanes_with_swing_cost=sum(r["swing_cost"] < 0. for r in results),
                lanes_with_precontact_swing_cost=sum(r["swing_cost_before_first_contact"] < 0. for r in results),
                first_tread_strikes=cases, lanes=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contact_panel", type=Path)
    parser.add_argument("sole_file", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = score(args.contact_panel, args.sole_file)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({k:v for k,v in report.items() if k not in ("lanes", "first_tread_strikes")})
