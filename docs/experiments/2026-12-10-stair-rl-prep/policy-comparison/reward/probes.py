# Author: Codex (IIC)
"""Idealized event sequences for reward logic. These do not represent robot trajectories."""
import csv
import sys
from pathlib import Path

import numpy as np

from score import HERE, approach_credit, classify, load, ordered, terminal_credits


def run():
    cfg = load(HERE / "config.json")
    horizon = round(cfg["horizon_s"]/cfg["policy_dt_s"])
    contact = np.ones((40, 2), dtype=bool)
    forces = np.full((40, 2), 200.)
    xyz = np.zeros((40, 3, 3))
    xyz[:, 1:, 0] = np.linspace(0., 1., 40)[:, None]
    slide_approach = approach_credit(contact, forces, xyz, 1, .85, 34.445, 10, .05).sum()
    assert slide_approach == 0.
    rows = []
    # Each level receives a 40 ms load pulse. Times in the reward timeline below
    # are constructed for the probes. No contact force, tilt, or slip is claimed measured.
    def probe(name, feet, slipping=False, hold=False, exit=False, source="time_limit",
              terminal=None, skipped=False, approach=0.):
        force = np.zeros((80,4,2))
        speed = np.zeros_like(force)
        for i, foot in enumerate(feet):
            level = 3 if skipped else i
            force[20*i:20*i+20, level, foot] = 200.
            speed[20*i:20*i+20, level, foot] = .4 if slipping else 0.
        nominal, milestones = ordered(force, speed, 344.45, cfg)
        outcome = classify(source, exit, hold, len(milestones), 4)
        end = horizon-1 if terminal is None else terminal
        elapsed = (end+1)*cfg["policy_dt_s"]
        r = np.full(end+1, cfg["weights"]["time_s"]*cfg["policy_dt_s"])
        if approach:
            r[9] += cfg["weights"]["approach"]*approach
        for i,_ in enumerate(milestones):
            r[20+10*i] += cfg["weights"]["support"]/4
        r[-1] += sum(terminal_credits(outcome, elapsed, cfg).values())
        result = dict(probe=name, source="synthetic", ordinary_levels=len(nominal),
                      slow_slip_levels=len(milestones), hold=int(hold), reason=outcome,
                      terminal_action=end, gamma1=round(float(r.sum()), 9),
                      gamma0995=round(float(np.dot(cfg["sensitivity_gamma"]**np.arange(end+1),r)), 9))
        rows.append(result)
        return result

    idle = probe("idle_to_deadline", ())
    wall = probe("slide_without_lift_or_top_load", (), approach=slide_approach)
    assert wall["gamma1"] == idle["gamma1"]
    s = probe("first_support_then_stall", (0,))
    left = probe("alternate_left_first_and_hold", (0,1,0,1), hold=True, source="landing_stabilized", terminal=359)
    right = probe("alternate_right_first_and_hold", (1,0,1,0), hold=True, source="landing_stabilized", terminal=359)
    repeat = probe("same_foot_every_tread_and_hold", (1,1,1,1), hold=True, source="incomplete_descent")
    skip = probe("direct_jump_to_landing_and_hold", (1,), skipped=True, hold=True, source="incomplete_descent")
    slip = probe("sliding_tread_contact_and_hold", (1,0,1,0), slipping=True, hold=True, source="landing_stabilized")
    early = probe("early_guard", (), source="hardware_limit_exceeded", terminal=50)
    late = probe("late_guard", (), source="hardware_limit_exceeded", terminal=450)
    edge = probe("ordered_levels_then_outside", (0,1,0,1), hold=True, exit=True, source="course_exit")
    assert left["gamma1"] == right["gamma1"] and left["reason"] == "complete"
    assert early["gamma1"] == late["gamma1"] < idle["gamma1"] < s["gamma1"] < left["gamma1"]
    assert repeat["slow_slip_levels"] == 1 and skip["slow_slip_levels"] == 0
    assert slip["ordinary_levels"] == 4 and slip["slow_slip_levels"] == 0
    assert edge["reason"] == "course_exit" and all(r["gamma1"] < 0 for r in rows if r["reason"] != "complete")
    return rows


if __name__ == "__main__":
    rows = run()
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
