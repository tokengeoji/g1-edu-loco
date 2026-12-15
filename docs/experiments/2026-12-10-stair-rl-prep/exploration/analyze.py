# Author: Codex (IIC)
"""Audit exploration innovations, raw log probabilities, full guard events and paired outcomes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(folder, source, sigma, spec, session):
    meta, result = load(folder / "manifest.json"), load(folder / "result.json")
    if folder != source:
        ref = load(source / "manifest.json")
        for key in ("initial_qpos","initial_qvel","initial_y_m","xml_sha256","urdf_sha256","model_sha256",
                    "camera","physics_dt_s","policy_dt_s","forward_m_s","body_scales","initial_knee_offset_rad",
                    "duration_limit_s","landing_hold_s","depth_delay_ticks","integrator","solver","iterations"):
            assert ref[key] == meta[key], (folder, key)
        assert load(folder / "terrain.json")["design"] == load(source / "terrain.json")["design"]
    assert meta["status"] == result["trace_status"] == "COMPLETE"
    with np.load(folder / "physics_steps.npz") as p, np.load(folder / "commands.npz") as c:
        steps, g, foot = p["contact_step"], p["contact_terrain_geom"], p["contact_foot"]
        loaded = ((g >= 0) & (foot >= 0) & np.char.startswith(p["geom_names"],"iic_tread_")[np.maximum(g,0)] &
                  p["accepted"][steps] & p["contact_top"] & (p["contact_dist_m"] <= 0) &
                  (p["contact_wrench_local"][:,0] > 0))
        top = float(p["time_pre_s"][steps[loaded].min()]) if loaded.any() else None
        counts = result["hardware_limits"]["command_clips"]
        assert counts["position_joint_updates"] == np.count_nonzero(c["position_clip_mask"])
        assert counts["target_rate_joint_updates"] == np.count_nonzero(c["rate_clip_mask"])
        # Same threshold and denominator as VirtualG1.step(a target).
        torque_clip = np.count_nonzero(abs(p["torque_applied_nm"] - p["torque_requested_nm"]) > 1e-10)
        assert counts["torque_joint_substeps"] == torque_clip
    rejected = result["outcome"] == "hardware_limit_exceeded"
    violations = load(folder / "rejected_step.json")["violations"] if rejected else []
    data = dict(run_id=folder.name, spawn_seed=spec["spawn_seed"], initial_y_m=spec["initial_y_m"], sigma=sigma,
                innovation_seed=spec["innovation_seed"] if sigma else None, status="VALID", outcome=result["outcome"],
                first_tread_load_s=top, last_accepted_s=result["sim_time_s"],
                rejected_candidate_s=result["hardware_limits"]["rejected_substep_time_s"],
                guard_field="|".join(v["field"] for v in violations), guard_joint="|".join(v["joint"] for v in violations),
                n_inferences=meta["inferences"], n_candidates=meta["candidate_steps"],
                position_clip_joint_updates=counts["position_joint_updates"], rate_clip_joint_updates=counts["target_rate_joint_updates"],
                torque_clip_joint_steps=torque_clip, rms_raw_sample_minus_mean=None, mean_replay_max_abs=None,
                unchanged_policy_ratio_max_error=None, mean_old_logprob=None)
    epsilon = None
    if sigma:
        with np.load(folder / "exploration.npz") as x, np.load(folder / "policy_steps.npz") as p:
            mu, action, epsilon = x["mean"], x["sampled_raw"], x["epsilon"]
            np.testing.assert_array_equal(x["inference_id"], p["inference_id"])
            np.testing.assert_array_equal(x["time_s"], p["time_s"])
            np.testing.assert_array_equal(action, p["action"])
            rng = np.random.Generator(np.random.PCG64(spec["innovation_seed"]))
            np.testing.assert_array_equal(rng.standard_normal(epsilon.shape).astype(np.float32), epsilon)
            np.testing.assert_array_equal(action, mu + np.float32(sigma)*epsilon)
            reeval = np.concatenate([session.run(None, {session.get_inputs()[0].name: actor[None]})[0]
                                     for actor in p["actor_input"]])
            max_abs = float(np.max(np.abs(reeval-mu)))
            assert max_abs <= 1e-5
            dz = action.astype(np.float64) - reeval.astype(np.float64)
            logp = -0.5*np.square(dz / sigma).sum(axis=1) - action.shape[1] * np.log(sigma*np.sqrt(2*np.pi))
            data.update(rms_raw_sample_minus_mean=float(np.sqrt(np.mean(np.square(action.astype(float)-mu)))),
                        mean_replay_max_abs=max_abs, unchanged_policy_ratio_max_error=float(abs(np.exp(logp-x["old_log_prob_raw"])-1).max()),
                        mean_old_logprob=float(x["old_log_prob_raw"].mean()))
    return data, epsilon


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw","matrix","model","output"):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    plan=load(a.raw / "plan.json")
    assert (a.raw / "plan.json").read_bytes() == (HERE / "plan.json").read_bytes()
    source_model=(a.model / "exported/actor.onnx").read_bytes()
    assert hashlib.sha256(source_model).hexdigest()==plan["fixed_inputs"]["stair_actor_sha"]
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(source_model,opts,providers=["CPUExecutionProvider"])
    rows, prefixes=[],[]
    for spec in plan["runs"]:
        ref=a.matrix / "M1" / spec["baseline_id"]
        base,_=audit(ref,ref,0.,spec,session)
        rows.append(base)
        eps=[]
        for sigma in plan["sigmas"]:
            f=a.raw / f"S{int(round(sigma*100)):02d}-seed{spec['spawn_seed']}"
            row,innovation=audit(f,ref,sigma,spec,session)
            rows.append(row)
            eps.append(innovation)
        n=min(map(len,eps))
        np.testing.assert_array_equal(eps[0][:n],eps[1][:n])
        prefixes.append(n)
    a.output.mkdir(exist_ok=True,parents=True)
    write_csv(a.output / "trials.csv",rows)
    groups=[]
    for sigma in (0.,*plan["sigmas"]):
        g=[r for r in rows if r["sigma"]==sigma]
        succ=sum(r["outcome"]=="landing_reached" for r in g)
        guard=[r for r in g if r["outcome"]=="hardware_limit_exceeded"]
        ncmd=29*sum(r["n_inferences"] for r in g)
        nsub=29*sum(r["n_candidates"] for r in g)
        qc=sum(r["position_clip_joint_updates"] for r in g)
        rc=sum(r["rate_clip_joint_updates"] for r in g)
        tc=sum(r["torque_clip_joint_steps"] for r in g)
        groups.append(dict(sigma=sigma,trials=len(g),success=succ,guard=len(guard),
                           invalid=0,guard_before_first_tread=sum(r["first_tread_load_s"] is None for r in guard),
                           guard_after_first_tread=sum(r["first_tread_load_s"] is not None for r in guard),
                           joint_commands=ncmd,position_clips=qc,position_clip_pct=100*qc/ncmd,rate_clips=rc,
                           rate_clip_pct=100*rc/ncmd,joint_substeps=nsub,torque_clips=tc,torque_clip_pct=100*tc/nsub))
    write_csv(a.output / "conditions.csv",groups)
    summary=dict(common_innovation_rows=sum(prefixes),replay_ort=ort.__version__,
                 max_mean_error=max(r["mean_replay_max_abs"] or 0. for r in rows),
                 max_unchanged_policy_ratio_error=max(r["unchanged_policy_ratio_max_error"] or 0. for r in rows),
                 baseline_to_sigma_pairs={str(s):dict(Counter((r0["outcome"]+" -> "+r["outcome"]) for r0,r in zip(
                     [r for r in rows if r["sigma"]==0],[r for r in rows if r["sigma"]==s]))) for s in plan["sigmas"]})
    (a.output/"checks.json").write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == "__main__":
    main()
