#!/usr/bin/env python3
"""Comprehensive verification suite for ~/g1-local-eval."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics import evaluate_episode
from simulation.policy.check_episode import validate

SMOKE_RESULTS = ROOT / "results"
VERIFY_TMP = ROOT / "tests" / "_verify_out"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_matrix_invariants():
    matrix = json.loads((ROOT / "eval_matrix.json").read_text(encoding="utf-8"))
    eps = matrix["episodes"]
    assert len(eps) == 37
    assert matrix["panel_counts"] == {"A": 10, "B": 9, "C-1": 6, "C-2": 12}
    assert len({e["episode_id"] for e in eps}) == 37
    assert len({e["seed"] for e in eps}) == 37
    baseline = {
        "approach_m": 0.85,
        "initial_y_m": 0.0,
        "initial_yaw_deg": 0.0,
        "terrain_friction": 1.0,
        "depth_delay_exposures": 0,
        "depth_delay_ticks": 0,
    }
    for ep in eps:
        assert ep["depth_delay_ticks"] == 0
        if ep["panel"] == "C-2":
            changed = [k for k, v in baseline.items() if ep[k] != v]
            assert len(changed) == 1, (ep["episode_id"], changed)
    print("[PASS] eval_matrix.json invariants (37 episodes, fixed seeds, C-2 single-perturbation)")


def test_smoke_csvs_and_low_friction():
    summary_path = SMOKE_RESULTS / "public_stair" / "summary.csv"
    compare_path = SMOKE_RESULTS / "compare_report.csv"
    assert summary_path.is_file() and compare_path.is_file()

    with summary_path.open(encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    assert len(srows) == 4
    assert {r["panel"] for r in srows} == {"A", "B", "C-1", "C-2"}
    required_7 = (
        "completion",
        "pass_rate",
        "edge_violation_rate",
        "mean_feet_slide",
        "mean_action_rate",
        "peak_torque_ratio",
        "termination_reason",
    )
    for col in required_7:
        assert col in srows[0], f"Missing column {col}"

    by_id = {r["episode_id"]: r for r in srows}
    # Verify baseline friction == 1.0 vs low-friction == 0.5 directly in terrain.json and physics_steps.npz.
    base_dir = SMOKE_RESULTS / "public_stair" / "episodes" / "A_up_17x33_center"
    fric_dir = SMOKE_RESULTS / "public_stair" / "episodes" / "C2_up_17x33_low_friction"

    base_terr = json.loads((base_dir / "terrain.json").read_text(encoding="utf-8"))
    fric_terr = json.loads((fric_dir / "terrain.json").read_text(encoding="utf-8"))
    assert all(abs(g["friction"][0] - 1.0) < 1e-9 and g["priority"] == 0 for g in base_terr["world_geoms"])
    assert all(abs(g["friction"][0] - 0.5) < 1e-9 and g["priority"] == 1 for g in fric_terr["world_geoms"])

    for label, ep_dir, expected_mu in (("baseline", base_dir, 1.0), ("low_friction", fric_dir, 0.5)):
        validate(ep_dir)
        with np.load(ep_dir / "physics_steps.npz", allow_pickle=False) as p:
            n_acc = int(p["accepted"].sum())
            mask = (
                (p["contact_step"] < n_acc)
                & (p["contact_foot"] >= 0)
                & (p["contact_terrain_geom"] >= 0)
                & (p["contact_dist_m"] <= 0.0)
                & (p["contact_wrench_local"][:, 0] > 0.0)
            )
            assert np.any(mask), f"No valid foot-terrain contacts in {label}"
            frics = p["contact_friction_slide"][mask]
            assert np.allclose(frics, expected_mu, atol=1e-9, rtol=0.0), (label, frics.min(), frics.max())

    base_slide = float(by_id["A_up_17x33_center"]["mean_feet_slide"])
    lowf_slide = float(by_id["C2_up_17x33_low_friction"]["mean_feet_slide"])
    assert lowf_slide != base_slide, "Expected low-friction episode to exhibit different slip"
    assert abs(float(by_id["C2_up_17x33_low_friction"]["effective_friction_min"]) - 0.5) < 1e-4
    assert abs(float(by_id["C2_up_17x33_low_friction"]["effective_friction_max"]) - 0.5) < 1e-4

    # Verify compare_report.csv has A, B, C-1, C-2, ALL
    with compare_path.open(encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    assert [r["panel"] for r in crows] == ["A", "B", "C-1", "C-2", "ALL"]
    print(
        f"[PASS] Low friction 0.5 verified: solver contact mu=0.5000 (priority=1) vs baseline mu=1.0000; "
        f"mean_feet_slide {base_slide:.6f} -> {lowf_slide:.6f} m/s"
    )


def test_30hz_depth_delay_and_yaw_and_generalized_onnx_and_runtime_error():
    if VERIFY_TMP.exists():
        shutil.rmtree(VERIFY_TMP)
    VERIFY_TMP.mkdir(parents=True, exist_ok=True)

    # Create a bad-shape model directory (swapped actor.onnx into encoder.onnx) to verify I/O check -> runtime_error.
    bad_shape_dir = VERIFY_TMP / "bad_shape_model"
    bad_shape_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "models/public_stair/exported/actor.onnx", bad_shape_dir / "encoder.onnx")
    shutil.copy2(ROOT / "models/public_stair/exported/actor.onnx", bad_shape_dir / "actor.onnx")

    # Missing model directory -> runtime_error.
    bad_missing_dir = VERIFY_TMP / "nonexistent_model"

    models_args = [
        f"public_stair={ROOT / 'models/public_stair'}",
        f"bad_shape={bad_shape_dir}",
        f"bad_missing={bad_missing_dir}",
    ]

    # Also test a non-public trained ONNX (flat layout without params/env.yaml) if locally present!
    ppo94_model = Path.home() / "Downloads/g1-mujoco-ppo94/model"
    tested_non_public = False
    if (ppo94_model / "encoder.onnx").is_file() and (ppo94_model / "actor.onnx").is_file():
        models_args.append(f"ppo94_flat={ppo94_model}")
        tested_non_public = True

    out_dir = VERIFY_TMP / "results"
    cmd = [
        sys.executable,
        str(ROOT / "run_compare.py"),
        "--models",
        *models_args,
        "--episodes",
        "C2_up_17x33_depth_delay_1f",
        "C2_up_17x33_yaw_p10deg",
        "--output-dir",
        str(out_dir),
        "--workers",
        "2",
    ]
    subprocess.run(cmd, check=True)

    # 1. Verify 30 Hz depth 1-frame exposure delay vs 50 Hz 1-tick delay!
    delay_dir = out_dir / "public_stair" / "episodes" / "C2_up_17x33_depth_delay_1f"
    base_dir = SMOKE_RESULTS / "public_stair" / "episodes" / "A_up_17x33_center"
    validate(delay_dir)

    delay_manifest = json.loads((delay_dir / "manifest.json").read_text(encoding="utf-8"))
    assert delay_manifest["depth_delay_exposures"] == 1
    assert delay_manifest["depth_delay_ticks"] == 0

    with (
        np.load(delay_dir / "depth_frames.npz", allow_pickle=False) as d,
        np.load(delay_dir / "policy_steps.npz", allow_pickle=False) as p,
        np.load(base_dir / "policy_steps.npz", allow_pickle=False) as pb,
    ):
        exp_t = d["exposure_s"]
        pol_t = p["time_s"]
        fids = p["frame_id"]
        ages = p["frame_age_s"]

        # Confirm 30 Hz exposure timestamps (0.000, 0.034, 0.068, 0.100, ...)
        assert abs(exp_t[0] - 0.000) < 1e-9
        assert abs(exp_t[1] - 0.034) < 1e-9
        assert abs(exp_t[2] - 0.068) < 1e-9
        assert abs(exp_t[3] - 0.100) < 1e-9

        # Confirm EVERY inference uses exact 30 Hz 1-exposure-delayed frame_id
        ix = np.arange(len(pol_t))[:, None]
        sel = np.maximum(0, ix - 5 * np.arange(7, -1, -1))
        latest_at_sel = np.searchsorted(exp_t, pol_t[sel], side="right") - 1
        expected_30hz_delay = np.maximum(0, latest_at_sel - 1)
        np.testing.assert_array_equal(fids, expected_30hz_delay)

        # Crucially prove it is NOT 50 Hz 1-tick delay!
        # At inference 3 (t = 0.060 s):
        #   - 50 Hz 1-tick delay selects t_prev = 0.040 s -> latest exposure at 0.040 s is frame 1 (0.034 s) -> age 0.026 s
        #   - 30 Hz 1-exposure delay uses latest(0.060 s) - 1 = 1 - 1 = frame 0 (0.000 s) -> age 0.060 s!
        assert abs(pol_t[3] - 0.060) < 1e-9
        assert int(fids[3, -1]) == 0, f"Expected frame 0 at t=0.060s under 30Hz 1-frame delay, got {fids[3, -1]}"
        assert abs(ages[3, -1] - 0.060) < 1e-9
        # At inference 6 (t = 0.120 s):
        #   - 50 Hz 1-tick delay selects t_prev = 0.100 s -> frame 3 (0.100 s)
        #   - 30 Hz 1-exposure delay uses latest(0.120 s) - 1 = 3 - 1 = frame 2 (0.068 s) -> age 0.052 s!
        assert abs(pol_t[6] - 0.120) < 1e-9
        assert int(fids[6, -1]) == 2, f"Expected frame 2 at t=0.120s under 30Hz 1-frame delay, got {fids[6, -1]}"
        assert abs(ages[6, -1] - 0.052) < 1e-9

        mean_age_base = float(np.mean(pb["frame_age_s"][2:, -1]))
        mean_age_delay = float(np.mean(ages[2:, -1]))
        delta_age_ms = 1000.0 * (mean_age_delay - mean_age_base)
        assert 28.0 <= delta_age_ms <= 39.0, f"Unexpected age delta: {delta_age_ms:.2f} ms"

    print(
        f"[PASS] 30 Hz depth 1-frame delay verified: t=0.060s uses frame 0 (age 60ms, not 50Hz-tick frame 1); "
        f"t=0.120s uses frame 2 (age 52ms, not frame 3); mean age +{delta_age_ms:.2f} ms vs baseline"
    )

    # 2. Verify yaw +10 deg perturbation applied accurately!
    yaw_dir = out_dir / "public_stair" / "episodes" / "C2_up_17x33_yaw_p10deg"
    validate(yaw_dir)
    with np.load(yaw_dir / "replay.npz", allow_pickle=False) as rep:
        w, x, y, z = rep["initial_body_quat_wxyz"][0]
        yaw_deg = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        assert abs(yaw_deg - 10.0) < 1e-6, f"Expected +10.0 deg initial torso yaw, got {yaw_deg}"
    print(f"[PASS] Initial yaw +10 deg verified: measured initial torso yaw = {yaw_deg:+.6f} deg")

    # 3. Verify bad_shape & bad_missing isolated as runtime_error with NA metrics!
    for bad_name in ("bad_shape", "bad_missing"):
        info = json.loads((out_dir / bad_name / "model_info.json").read_text(encoding="utf-8"))
        assert info["ok"] is False and info["io_verified"] is False
        with (out_dir / bad_name / "summary.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        for r in rows:
            assert r["termination_reason"] == "runtime_error"
            assert r["completion"] == "0"
            for col in ("pass_rate", "edge_violation_rate", "mean_feet_slide", "mean_action_rate", "peak_torque_ratio"):
                assert r[col] == "NA", (bad_name, col, r[col])
    print("[PASS] runtime_error isolation verified (mismatched ONNX shape & missing dir -> termination_reason=runtime_error, NA metrics)")

    # 4. Verify non-public trained ONNX (flat layout, no params/env.yaml) loaded & verified!
    if tested_non_public:
        info = json.loads((out_dir / "ppo94_flat" / "model_info.json").read_text(encoding="utf-8"))
        assert info["ok"] is True and info["io_verified"] is True
        assert info["model_info"]["is_public_release_sha256"] is False
        assert len(info["model_info"]["encoder_sha256"]) == 64
        assert len(info["model_info"]["actor_sha256"]) == 64
        validate(out_dir / "ppo94_flat" / "episodes" / "C2_up_17x33_depth_delay_1f")
        print(
            f"[PASS] Generalized non-public ONNX loading verified (flat layout + fallback env.yaml, "
            f"encoder={info['model_info']['encoder_sha256'][:12]}..., actor={info['model_info']['actor_sha256'][:12]}...)"
        )


def test_na_handling_edge_cases():
    """Synthesize minimal episode fixtures to verify NA handling for 0 tread supports, 0 contacts, <2 actions."""
    matrix = json.loads((ROOT / "eval_matrix.json").read_text(encoding="utf-8"))
    ep_spec = next(e for e in matrix["episodes"] if e["episode_id"] == "A_up_17x33_center")
    src_ep = SMOKE_RESULTS / "public_stair" / "episodes" / "A_up_17x33_center"

    # Case A: 0 tread support samples (strip all tread contacts, keep iic_floor contacts) -> edge_violation_rate == None (NA), slide != None
    case_a = VERIFY_TMP / "na_no_tread_support"
    if case_a.exists():
        shutil.rmtree(case_a)
    shutil.copytree(src_ep, case_a)
    with np.load(case_a / "physics_steps.npz", allow_pickle=False) as p:
        arrays = {k: p[k].copy() for k in p.files}
    names = [str(x) for x in arrays["geom_names"].tolist()]
    tread_ids = {i for i, n in enumerate(names) if n.startswith("iic_tread_")}
    keep = ~np.isin(arrays["contact_terrain_geom"], list(tread_ids))
    for k in list(arrays.keys()):
        if k.startswith("contact_"):
            arrays[k] = arrays[k][keep]
    np.savez_compressed(case_a / "physics_steps.npz", **arrays)
    m_a = evaluate_episode(case_a, ep_spec, "synthetic_no_tread")
    assert m_a["edge_violation_rate"] is None, m_a["edge_violation_rate"]
    assert m_a["diagnostics"]["n_tread_support_samples"] == 0
    assert m_a["mean_feet_slide"] is not None and m_a["mean_feet_slide"] >= 0.0
    assert m_a["mean_action_rate"] is not None
    assert m_a["peak_torque_ratio"] is not None

    # Case B: 0 valid contacts AND only 1 policy action -> edge_violation_rate, mean_feet_slide, mean_action_rate all None (NA)
    case_b = VERIFY_TMP / "na_no_contacts_1_action"
    if case_b.exists():
        shutil.rmtree(case_b)
    shutil.copytree(src_ep, case_b)
    with np.load(case_b / "physics_steps.npz", allow_pickle=False) as p:
        arrays = {k: p[k].copy() for k in p.files}
    for k in list(arrays.keys()):
        if k.startswith("contact_"):
            arrays[k] = arrays[k][:0]
    np.savez_compressed(case_b / "physics_steps.npz", **arrays)
    with np.load(case_b / "policy_steps.npz", allow_pickle=False) as pol:
        parrays = {k: pol[k].copy() for k in pol.files}
    parrays["action"] = parrays["action"][:1]
    np.savez_compressed(case_b / "policy_steps.npz", **parrays)
    m_b = evaluate_episode(case_b, ep_spec, "synthetic_zero_contact")
    assert m_b["edge_violation_rate"] is None
    assert m_b["mean_feet_slide"] is None
    assert m_b["mean_action_rate"] is None
    assert m_b["peak_torque_ratio"] is not None
    print("[PASS] NA handling verified (0 tread support -> edge=NA; 0 contacts -> slide=NA; <2 actions -> action_rate=NA)")


def test_offline_replay_no_resim():
    """Verify --render-only replays recorded states into MP4 without touching physics_steps.npz or replay.npz."""
    ep_dir = SMOKE_RESULTS / "public_stair" / "episodes" / "A_up_17x33_center"
    phys = ep_dir / "physics_steps.npz"
    rep = ep_dir / "replay.npz"
    mp4 = ep_dir / "replay.mp4"
    vjson = ep_dir / "video.json"

    phys_before = (phys.stat().st_mtime_ns, sha256(phys))
    rep_before = (rep.stat().st_mtime_ns, sha256(rep))

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "run_compare.py"),
            "--models",
            f"public_stair={ROOT / 'models/public_stair'}",
            "--episodes",
            "A_up_17x33_center",
            "B_cont_14x30",
            "C1_down_16x31",
            "C2_up_17x33_low_friction",
            "--render-panel",
            "A",
            "--render-failures",
            "--render-only",
            "--force-render",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    assert (phys.stat().st_mtime_ns, sha256(phys)) == phys_before, "physics_steps.npz was modified during render!"
    assert (rep.stat().st_mtime_ns, sha256(rep)) == rep_before, "replay.npz was modified during render!"
    assert mp4.is_file() and mp4.stat().st_size > 10000
    vmeta = json.loads(vjson.read_text(encoding="utf-8"))
    assert vmeta["replay_sha256"] == rep_before[1]
    assert vmeta["mp4_sha256"] == sha256(mp4)
    print("[PASS] Offline replay verified: physics_steps.npz & replay.npz untouched; MP4 matches recorded replay SHA-256")


def test_container_tmp_cleaned():
    proc = subprocess.run(
        ["docker", "exec", "jsj-g1-mujoco-official", "bash", "-c", "ls -A /tmp/g1-local-eval 2>/dev/null || true"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Leftover staging files in container: {proc.stdout}"
    print("[PASS] Container /tmp/g1-local-eval cleaned up with zero leftovers")


def main():
    test_matrix_invariants()
    test_smoke_csvs_and_low_friction()
    test_30hz_depth_delay_and_yaw_and_generalized_onnx_and_runtime_error()
    test_na_handling_edge_cases()
    test_offline_replay_no_resim()
    test_container_tmp_cleaned()
    # Clean temporary verification outputs so workspace stays tidy.
    if VERIFY_TMP.exists():
        shutil.rmtree(VERIFY_TMP)
    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
