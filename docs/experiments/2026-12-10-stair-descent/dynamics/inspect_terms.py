# Author: Codex (IIC)
"""Read solver force balance at the right ankle during selected full-trace reruns."""
import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

from simulation.policy import rollout
from simulation.policy.physics_trace import PhysicsTrace


def groups(robot):
    """Group solved constraint rows by the two geoms that generated each contact."""
    m, d = robot.model, robot.data
    foot = {body: side for body, side in zip(robot.feet, ("left", "right"))}
    contact_group = []
    for c in d.contact:
        g0, g1 = c.geom
        if m.geom_bodyid[g0] in foot:
            g0, g1 = g1, g0
        surface, side = m.geom(g0).name, foot.get(m.geom_bodyid[g1])
        if side and surface == "iic_upper_approach":
            contact_group.append("upper_" + side)
        elif side and (surface.startswith("iic_tread_") or surface == "iic_landing"):
            contact_group.append("lower_feet")
        else:
            contact_group.append("other_contact")
    is_contact = d.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    labels = np.full(d.nefc, "other_constraint", dtype="U20")
    if is_contact.any():
        labels[is_contact] = np.asarray(contact_group)[d.efc_id[is_contact]]
    parts = {}
    for name in ("upper_left", "upper_right", "lower_feet", "other_contact", "other_constraint"):
        qforce = np.zeros(m.nv)
        if np.any(labels == name):
            mujoco.mj_mulJacTVec(m, d, qforce, np.where(labels == name, d.efc_force, 0.))
        parts[name] = qforce
    np.testing.assert_allclose(sum(parts.values()), d.qfrc_constraint, rtol=2e-10, atol=2e-8)
    return parts


def measure(robot, pre_v, action_id, accepted):
    m, d = robot.model, robot.data
    axis = int(m.jnt_dofadr[m.joint("right_ankle_pitch_joint").id])
    inertia = np.empty((m.nv, m.nv))
    mujoco.mj_fullM(m, inertia, d.qM)
    own = np.zeros(m.nv)
    own[axis] = d.qfrc_actuator[axis]
    parts = dict(ankle_motor=own, other_motors=d.qfrc_actuator-own, passive=d.qfrc_passive,
                 bias=-d.qfrc_bias, applied=d.qfrc_smooth-d.qfrc_actuator-d.qfrc_passive+d.qfrc_bias)
    parts.update(groups(robot))
    accelerations = np.linalg.solve(inertia, np.column_stack(list(parts.values())))
    summed = accelerations.sum(axis=1)
    np.testing.assert_allclose(summed, d.qacc, rtol=1e-8, atol=5e-7)
    row = dict(inference_id=action_id, accepted=int(accepted), pre_s=round(d.time-m.opt.timestep, 6),
               post_s=round(d.time, 6), pre_dq_rad_s=pre_v, post_dq_rad_s=d.qvel[axis],
               motor_nm=d.qfrc_actuator[axis], solver_acc_rad_s2=d.qacc[axis],
               integrator_dv_over_dt_rad_s2=(d.qvel[axis]-pre_v)/m.opt.timestep,
               all_dof_closure_max_rad_s2=float(abs(summed-d.qacc).max()))
    row.update({key+"_acc_rad_s2": value for key, value in zip(parts, accelerations[axis])})
    return row


def verify(source, repeat):
    checked = 0
    for stem in ("depth_frames", "policy_steps", "commands", "physics_steps"):
        with np.load(source/(stem+".npz")) as a, np.load(repeat/(stem+".npz")) as b:
            assert set(a.files) == set(b.files)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
                checked += 1
    assert (source/"trajectory.csv").read_bytes() == (repeat/"trajectory.csv").read_bytes()
    a, b = [json.loads((p/"result.json").read_text()) for p in (source, repeat)]
    for key in ("outcome", "sim_time_s", "hardware_limits", "descent_ordered_levels"):
        assert a[key] == b[key]
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_stage", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    selection = ("down-h050-s1000", "down-h100-s1000", "down-h100-s1001", "down-h150-s1000")
    records, checks = [], []
    original = PhysicsTrace.finish
    for name in selection:
        source, repeat = args.reference_stage/name, args.output/name
        meta = json.loads((source/"manifest.json").read_text())
        assert meta["run_id"] == name and meta["status"] == "COMPLETE"
        with np.load(source/"physics_steps.npz") as phys:
            levels = np.flatnonzero(np.char.startswith(phys["geom_names"], "iic_tread_"))
            parents = phys["contact_step"]
            loaded = ((phys["contact_foot"] >= 0) & phys["contact_top"] & (phys["contact_dist_m"] <= 0)
                      & (phys["contact_wrench_local"][:, 0] > 0) & phys["accepted"][parents]
                      & np.isin(phys["contact_terrain_geom"], levels))
            first_s = phys["time_pre_s"][parents[loaded].min()] if loaded.any() else None
            terminal_s = phys["time_post_s"][-1]
        def instrument(trace, robot, request, applied, accepted, tick):
            end = robot.data.time
            if ((1.8 <= end <= 3.2) or abs(end-terminal_s) <= .202 or
                    (first_s is not None and abs(end-first_s) <= .202)):
                axis = rollout.JOINTS.index("right_ankle_pitch_joint")
                records.append(dict(run_id=name, **measure(robot, trace.dq_pre[axis], tick, accepted)))
            return original(trace, robot, request, applied, accepted, tick)
        argv = list(meta["argv"])
        argv[argv.index("--output")+1] = str(repeat)
        with patch.object(PhysicsTrace, "finish", instrument), patch.object(sys, "argv", argv):
            with (args.output/(name+".log")).open("x") as log, contextlib.redirect_stdout(log):
                rollout.main()
        checks.append(dict(run_id=name, original_outcome=meta["outcome"], identical_npz_fields=verify(source, repeat),
                           first_lower_load_s=first_s, terminal_s=terminal_s))
    with (args.output/"terms.csv.gz").open("xb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, records[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
    report = dict(mujoco=mujoco.__version__, numpy=np.__version__, rows=len(records), checks=checks,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  closure_max_rad_s2=max(r["all_dof_closure_max_rad_s2"] for r in records))
    (args.output/"checks.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
