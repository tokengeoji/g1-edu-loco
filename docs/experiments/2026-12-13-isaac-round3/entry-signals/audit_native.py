"""Check live sampled PPO rewards and response windows against the archived Isaac physics."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_contact_curriculum import FirstAscentLipResponse, FirstAscentLipAction
from simulation.isaaclab.stair_course import Contact, Course, CourseTracker, MAX_SUPPORT_SLIP, strict_course_report_valid
from simulation.isaaclab.stair_dense_audit import digest
from simulation.isaaclab.stair_dense_signals import CLEARANCE, DenseSignal, edge_table, sole_spheres
from simulation.isaaclab.stair_first_contact import classify_first_contact
from simulation.isaaclab.stair_first_landing import FirstTreadPlacement, PROFILE


def lane_arrays(data, prefix, fields, sid):
    selected = data[f"{prefix}_slot"] == sid
    return {name: data[f"{prefix}_{name}"][selected] for name in fields.split()}


def grace(lane, support, actions, phys, contact, course, names):
    start = support["response_start_tick"]
    if start is None:
        return None
    end = lane["accepted_ticks"]
    first = support["strict_first_contact_violation"]
    assert first == {"cause": "foot_side_collision", "tick": start}
    assert start <= end <= start + 20 and lane["outcome"] != "complete"
    p = contact["points"]
    valid = ((contact["accepted_tick"] >= start) & (p[:, 0] > 0) & (contact["sensor_id"] < 2) & (p[:, 6] < .95))
    ticks = contact["accepted_tick"][valid]
    force = p[valid, 0] * np.sqrt(np.maximum(0., 1. - p[valid, 6].astype(float)**2))
    hist = np.bincount(ticks - start, weights=force * .002, minlength=end - start + 1)
    # Force computation in the live parser uses double for nz after converting
    # its stored Python scalar. Both reconstructions agree within 1 micronewton second.
    impulse = support["side_impulse_ns"]
    # On a simultaneous hard body collision the guard prioritizes the body before accumulating that tick.
    included = hist[:-1] if lane["outcome"] == "body_collision" else hist
    np.testing.assert_allclose(included.sum(), impulse, atol=1e-6, rtol=1e-6)
    assert hist[0] < FirstAscentLipResponse.impulse_budget_ns
    issued = [int(t) for t in actions["episode_tick"] if start <= t < start + 20]
    assert issued == support["response_policy_action_ticks"]
    i = np.flatnonzero(phys["accepted_tick"] == start)[0]
    last = phys["accepted_tick"][-1]
    assert last == end
    first_points = np.flatnonzero(valid & (contact["accepted_tick"] == start))
    guard = max(first_points, key=lambda j: p[j, 0])
    foot = int(contact["sensor_id"][guard])
    at_impact = phys["foot_pose"][i, foot, :3]
    at_end = phys["foot_pose"][-1, foot, :3]
    indexed = np.searchsorted(actions["episode_tick"], issued)
    variations = []
    for index in indexed:
        actual = actions["applied_target"][index]
        prior = actions["applied_target"][index-1]
        variations.append(float(np.sqrt(np.mean((actual - prior)**2))))
    held_ticks = min(10, end - issued[0]) if issued else 0
    return dict(slot=lane["slot"], course=course.kind, rise_m=course.rise_m, going_m=course.going_m,
                start=start, end=end, foot=foot, terminal=lane["outcome"],
                strict_front_surface=names[contact["surface_id"][guard]],
                normal_z=float(p[guard, 6]), impulse_per_tick_ns=hist.tolist(), counted_impulse_ns=impulse,
                deferred_ticks=support["response_deferred_ticks"], issued_action_ticks=issued,
                first_fresh_action_held_ticks=held_ticks,
                cumulative_escalation_tick=support.get("cumulative_escalation_tick"),
                instantaneous_escalation_tick=support.get("instantaneous_escalation_tick"),
                applied_target_change_rms_rad=variations, foot_dx_after_strike_m=float(at_end[0]-at_impact[0]),
                foot_dz_after_strike_m=float(at_end[2]-at_impact[2]), final_tick_forbidden_foot=bool(hist[-1] > 0))


def audit(training, row, shapes, shapes_sha):
    archive = row["episode_archive"]
    receipt = training/"partial-traces"/archive["receipt_path"]
    meta = json.loads(receipt.read_text())
    assert digest(receipt) == archive["receipt_sha256"] == receipt.parent.name
    path = receipt.parent/meta["dataset"]["path"]
    assert digest(path) == meta["dataset"]["sha256"] == archive["dataset_sha256"]
    assert meta["policy_mode"] == "ppo_sample" and meta["checkpoint_sha256"] == archive["checkpoint_sha256"]
    fields = {"action": "episode_tick accepted_tick reward_terms applied_target",
              "physics": "accepted_tick action_tick foot_pose foot_surface_load",
              "contact": "accepted_tick sensor_id surface_id points"}
    with np.load(path, allow_pickle=False) as src:
        data = {f"{k}_{v}":src[f"{k}_{v}"] for k,names in fields.items() for v in ("slot "+names).split()}
    terms = meta["reward_names"]
    is_v2 = row["training_contact_profile"] == FirstAscentLipAction.mode
    checked_terms = [CLEARANCE, PROFILE, "contact_response_s"]
    if is_v2:
        checked_terms.append(FirstAscentLipAction.charge_term)
    cols = [terms.index(name) for name in checked_terms]
    names = meta["surface_names"]
    g = names.index("iic_tread_1")
    cells, windows, safe, collisions = [], [], [], 0
    max_error = np.zeros(len(cols))
    for lane in meta["lanes"]:
        sid, support = lane["slot"], lane["support"]
        a, p, c = [lane_arrays(data, k, fields[k], sid) for k in fields]
        n = lane["accepted_ticks"]
        assert np.array_equal(p["accepted_tick"], np.arange(1, n+1))
        ai = np.searchsorted(a["episode_tick"],p["action_tick"])
        assert np.array_equal(a["episode_tick"][ai],p["action_tick"])
        assert support["training_contact_profile"] == row["training_contact_profile"]
        assert support["training_contact_profile"] in (FirstAscentLipAction.mode, FirstAscentLipResponse.mode)
        course = Course(lane["course"], lane["rise_m"], going_m=lane["going_m"], safe_finish=True)
        threshold = support["support_threshold_n"]
        t = CourseTracker(course, threshold/(.1 * 9.81), ((0,1),(2,3)))
        xyz = p["foot_pose"]
        before = np.concatenate(([lane["initial_state"]["foot_pose"]], xyz[:-1]))
        loads = p["foot_surface_load"]
        clearance = DenseSignal(CLEARANCE, edge_table([course]), sole_spheres(shapes)).costs(
            before, xyz, loads[...,1].sum(axis=2), np.full(n, threshold), np.zeros(n), np.zeros((n,3)))
        heels, response = np.zeros(n), np.zeros(n)
        placement = FirstTreadPlacement([course], shapes)
        if course.up_treads:
            target = support["ascent_support_times_s"][0]
            until = min((round(x/.002) for x in target if x is not None), default=0)
            points, ticks = c["points"], c["accepted_tick"]
            other = (~np.isin(c["surface_id"], [g, names.index(course.approach_name)]) |
                     (c["sensor_id"] >= 2) | (points[:,6] < .95))
            bad = np.any(other & (points[:,0] > 0.) & (ticks <= until))
            violation = support["strict_first_contact_violation"]
            if until and not bad and not (violation and violation["tick"] <= until):
                for i in range(until):
                    force, speed = loads[i,:,g,1], loads[i,:,g,2]
                    good = (force >= threshold) & (speed <= MAX_SUPPORT_SLIP * force)
                    t.tick = i+1
                    t.up.update(np.vstack([good, np.zeros((course.steps-1,2),dtype=bool)]), t.tick)
                    # The native gate can abort on the same tick that first support qualifies.
                    if t.tick == n:
                        t.outcome = lane["outcome"]
                    heels[i] = placement.reward(0,t,xyz[i],())
        window = grace(lane, support, a, p, c, course, names)
        if window:
            windows.append(window)
            s, length = window["start"], window["deferred_ticks"]
            response[s-1:s-1+length] = -.5*.002
        marker = classify_first_contact(lane, names, meta["terrain_sensor_links"], c["accepted_tick"],
                                        c["sensor_id"], c["surface_id"], c["points"], policy_mode="ppo_sample")
        collisions += marker["collision_on_first_stair_contact"]
        if lane["outcome"] == "complete":
            assert not support["strict_first_contact_violation"] and strict_course_report_valid(support)
            safe.append(sid)
        action_rows = a["reward_terms"][:,cols]
        expected = np.vstack([np.bincount(ai, weights=v, minlength=len(a["episode_tick"]))
                              for v in (clearance,heels,response)]).T
        if is_v2:
            # Read every accepted side contact again. Reconstruct the per-action charge,
            # including costs on a last rejected candidate with no accepted physics.
            per_tick = np.zeros(n)
            accrued = 0.
            if window:
                hist = np.array(window["impulse_per_tick_ns"])
                if lane["outcome"] == "body_collision":
                    hist[-1] = 0.
                goals = .05*np.minimum(np.cumsum(hist)/.40,1.)
                accrue = np.diff(np.r_[0.,goals])
                per_tick[window["start"]-1:window["end"]] = -accrue
                accrued = goals[-1]
            charge = np.bincount(ai,weights=per_tick,minlength=len(action_rows))
            # Shortened responses, including a hard initial spike or rejection, settle the full debit.
            if window and window["deferred_ticks"] < 20 or not window and support["response_impulse_cost"] > 0.:
                due = .05 - accrued + .001*(20 - support["response_deferred_ticks"])
                charge[-1] -= due
            np.testing.assert_allclose(charge.sum(), -(support["response_impulse_cost"] + support["response_early_end_cost"]),
                                       atol=2e-7)
            expected = np.column_stack((expected,charge))
        err = np.abs(expected - action_rows)
        max_error = np.maximum(max_error, err.max(axis=0))
        np.testing.assert_allclose(action_rows, expected, rtol=1e-5, atol=2e-7)
        np.testing.assert_allclose(a["reward_terms"].sum(), lane["reward"], rtol=1e-7, atol=1e-8)
        assert not np.any((action_rows[:,1] > 0) & (action_rows[:,2] < 0)) or (
            window and support["ascent_support_times_s"][0] and min(v for v in support["ascent_support_times_s"][0] if v)
            < window["start"]*.002)
        cells.append(dict(slot=sid, outcome=lane["outcome"], actions=len(action_rows), swing_cost=float(clearance.sum()),
                          heel_bonus=float(heels.sum()), response_cost=float(response.sum()),
                          lip_impulse_and_early_end_cost=float(expected[:,3].sum()) if is_v2 else 0.,
                          hard_immediate_spike_tick=support.get("instantaneous_escalation_tick"), lane_return=lane["reward"]))
    n = len(cells)
    total = sum(x["lane_return"] for x in cells)
    np.testing.assert_allclose(total/n, row["mean_slot_return"], atol=5e-6, rtol=5e-6)
    assert Counter(x["outcome"] for x in cells) == row["episode_outcomes"]
    return dict(ppo_update=row["ppo_updates"], rollout=row["rollouts_attempted"], trials=n,
                behavior_checkpoint_sha256=meta["checkpoint_sha256"], behavior_policy_sha256=meta["behavior_policy_sha256"],
                receipt=str(receipt), receipt_sha256=archive["receipt_sha256"], dataset_sha256=archive["dataset_sha256"],
                sole_sha256=shapes_sha, accepted_adam_steps=row["optimizer_steps_this_update"],
                actions=sum(x["actions"] for x in cells), ppo_mean_return=row["mean_slot_return"],
                training_contact_profile=row["training_contact_profile"],
                reconstructed_mean_return=total/n, max_action_reward_error=dict(zip(checked_terms,max_error.tolist())),
                swing_cost=sum(x["swing_cost"] for x in cells), heel_bonus=sum(x["heel_bonus"] for x in cells),
                response_cost=sum(x["response_cost"] for x in cells),
                lip_impulse_and_early_end_cost=sum(x["lip_impulse_and_early_end_cost"] for x in cells),
                lanes_charged_swing=sum(x["swing_cost"]<0 for x in cells),
                lanes_earning_heel=sum(x["heel_bonus"]>0 for x in cells),
                first_contact_collisions=collisions,safe_slots=safe, windows=windows, lanes=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("sole_file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=326)
    parser.add_argument("--last", type=int, default=345)
    args = parser.parse_args()
    shapes = [[(np.array(s["linear"]), np.array(s["shift"]), s["radius_or_halfsize"], s["kind"] == "Sphere")
               for s in foot] for foot in json.loads(args.sole_file.read_text())["feet"].values()]
    args.output.mkdir(exist_ok=True,parents=True)
    for line in (args.training/"progress.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row.get("event") != "ppo_update" or not args.first <= row["ppo_updates"] <= args.last:
            continue
        path = args.output / f'ppo-{row["ppo_updates"]}.json'
        if path.exists():
            assert json.loads(path.read_text())["receipt_sha256"] == row["episode_archive"]["receipt_sha256"]
            continue
        audit_result = audit(args.training, row, shapes, digest(args.sole_file))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(audit_result,indent=2,allow_nan=False)+"\n")
        tmp.replace(path)
        print(f"Verified PPO {row['ppo_updates']}, {audit_result['actions']} actions",flush=True)
