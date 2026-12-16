#!/usr/bin/env python3
"""Compare multiple G1 stair ONNX policies under identical local MuJoCo conditions.

Usage:
  python run_compare.py --models ppo50=./models/ppo50 gpu0=./models/gpu0_best gpu1=./models/gpu1_latest \
      [--render-panel A] [--render-failures]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
DEFAULT_MATRIX = HERE / "eval_matrix.json"
DEFAULT_OUTPUT = HERE / "results"
DEFAULT_CONTAINER = "jsj-g1-mujoco-official"
HOST_PY310 = Path("/usr/bin/python3")

PANEL_ORDER = ("A", "B", "C-1", "C-2")
PANEL_ALIASES = {
    "A": ("A",),
    "B": ("B",),
    "C-1": ("C-1",),
    "C1": ("C-1",),
    "C-2": ("C-2",),
    "C2": ("C-2",),
    "C": ("C-1", "C-2"),
    "ALL": PANEL_ORDER,
}

SUMMARY_COLUMNS = [
    "model",
    "panel",
    "episode_id",
    "seed",
    "course",
    "step_height_cm",
    "step_depth_cm",
    "expected_steps",
    "perturbation",
    # 7 core physical metrics
    "completion",
    "pass_rate",
    "edge_violation_rate",
    "mean_feet_slide",
    "mean_action_rate",
    "peak_torque_ratio",
    "termination_reason",
    # diagnostics & artifacts
    "passed_steps",
    "strict_hold_ticks",
    "sim_time_s",
    "effective_friction_min",
    "effective_friction_max",
    "depth_delay_exposures",
    "raw_outcome",
    "video_mp4",
]

COMPARE_COLUMNS = [
    "panel",
    "model",
    "episodes",
    "valid_episodes",
    "runtime_errors",
    "completions",
    "completion_rate",
    "mean_pass_rate",
    "mean_edge_violation_rate",
    "edge_na_count",
    "mean_feet_slide",
    "feet_slide_na_count",
    "mean_action_rate",
    "mean_peak_torque_ratio",
    "max_peak_torque_ratio",
    "n_complete",
    "n_fall",
    "n_course_exit",
    "n_hardware_limit",
    "n_deadline",
    "n_runtime_error",
    "encoder_sha256",
    "actor_sha256",
    "io_verified",
]


def _host_python():
    if HOST_PY310.is_file():
        return str(HOST_PY310)
    return sys.executable


def _fmt(value, digits=6):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _mean_non_none(values):
    nums = [float(v) for v in values if v is not None]
    return (sum(nums) / len(nums)) if nums else None


def _max_non_none(values):
    nums = [float(v) for v in values if v is not None]
    return max(nums) if nums else None


def _parse_models(raw_specs):
    models = []
    seen = set()
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(f"Expected NAME=PATH in --models, got {spec!r}")
        name, path_str = spec.split("=", 1)
        name = name.strip()
        if not name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid model name: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate model name: {name!r}")
        seen.add(name)
        models.append((name, Path(path_str).expanduser().resolve()))
    return models


def _expand_panels(raw_panels):
    out = set()
    for item in raw_panels or []:
        key = item.strip().upper()
        if key not in PANEL_ALIASES:
            raise ValueError(f"Unknown panel {item!r}; valid values: A, B, C-1, C-2, C, ALL")
        out.update(PANEL_ALIASES[key])
    return out


def _check_container_running(container):
    proc = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", container],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or proc.stdout.strip() != "true":
        raise RuntimeError(
            f"Docker container {container!r} is not running. Start it before running evaluation."
        )


def _stage_runtime(container, stage_dir, matrix_path):
    subprocess.run(
        ["docker", "exec", container, "mkdir", "-p", stage_dir, f"{stage_dir}/models", f"{stage_dir}/episodes"],
        check=True,
    )
    for item in (HERE / "simulation", HERE / "run_mujoco.py", matrix_path):
        subprocess.run(["docker", "cp", str(item), f"{container}:{stage_dir}/"], check=True)
    # Normalize matrix filename inside stage if custom matrix filename was passed.
    if matrix_path.name != "eval_matrix.json":
        subprocess.run(
            ["docker", "exec", container, "cp", f"{stage_dir}/{matrix_path.name}", f"{stage_dir}/eval_matrix.json"],
            check=True,
        )


def _cleanup_stage(container, stage_dir):
    subprocess.run(["docker", "exec", container, "rm", "-rf", "--", stage_dir], check=False)


def _stage_and_inspect_model(container, stage_dir, model_name, host_model_dir):
    if not host_model_dir.is_dir():
        return {
            "ok": False,
            "model_name": model_name,
            "host_model_dir": str(host_model_dir),
            "error_type": "FileNotFoundError",
            "error": f"Model directory does not exist: {host_model_dir}",
            "io_verified": False,
        }
    remote_model_dir = f"{stage_dir}/models/{model_name}"
    subprocess.run(["docker", "exec", container, "rm", "-rf", "--", remote_model_dir], check=True)
    subprocess.run(["docker", "cp", str(host_model_dir), f"{container}:{remote_model_dir}"], check=True)
    proc = subprocess.run(
        [
            "docker", "exec",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1",
            "-w", stage_dir,
            container,
            "python3", "run_mujoco.py",
            "--inspect-model",
            "--model-dir", remote_model_dir,
            "--model-name", model_name,
        ],
        capture_output=True,
        text=True,
    )
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        payload = {
            "ok": False,
            "error_type": "SubprocessError",
            "error": (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip(),
        }
    payload["model_name"] = model_name
    payload["host_model_dir"] = str(host_model_dir)
    if payload.get("ok"):
        payload["io_verified"] = True
    else:
        payload["io_verified"] = False
    return payload


def _can_reuse_episode(ep_dir, expected_encoder_sha, expected_actor_sha):
    checks_path = ep_dir / "checks.json"
    manifest_path = ep_dir / "manifest.json"
    replay_path = ep_dir / "replay.npz"
    scene_path = ep_dir / "scene.mjb"
    if not (checks_path.is_file() and manifest_path.is_file() and replay_path.is_file() and scene_path.is_file()):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "COMPLETE":
            return False
        minfo = manifest.get("model_info") or {}
        if expected_encoder_sha and minfo.get("encoder_sha256") != expected_encoder_sha:
            return False
        if expected_actor_sha and minfo.get("actor_sha256") != expected_actor_sha:
            return False
        return True
    except Exception:
        return False


def _run_single_episode(container, stage_dir, model_name, ep, host_ep_dir, *, reuse_existing=False, model_info=None):
    ep_id = ep["episode_id"]
    enc_sha = (model_info or {}).get("encoder_sha256")
    act_sha = (model_info or {}).get("actor_sha256")
    if reuse_existing and _can_reuse_episode(host_ep_dir, enc_sha, act_sha):
        return ep_id, "reused"

    if host_ep_dir.exists():
        shutil.rmtree(host_ep_dir)
    host_ep_dir.parent.mkdir(parents=True, exist_ok=True)

    remote_ep_dir = f"{stage_dir}/episodes/{model_name}__{ep_id}"
    remote_model_dir = f"{stage_dir}/models/{model_name}"
    subprocess.run(["docker", "exec", container, "rm", "-rf", "--", remote_ep_dir], check=False)

    proc = subprocess.run(
        [
            "docker", "exec",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1",
            "-w", stage_dir,
            container,
            "python3", "run_mujoco.py",
            "--matrix", f"{stage_dir}/eval_matrix.json",
            "--episode-id", ep_id,
            "--model-dir", remote_model_dir,
            "--model-name", model_name,
            "--output", remote_ep_dir,
        ],
        capture_output=True,
        text=True,
    )
    # Copy output back even if run_mujoco captured a runtime_error (exit code 3).
    cp_proc = subprocess.run(
        ["docker", "cp", f"{container}:{remote_ep_dir}", str(host_ep_dir)],
        capture_output=True,
        text=True,
    )
    subprocess.run(["docker", "exec", container, "rm", "-rf", "--", remote_ep_dir], check=False)

    if cp_proc.returncode != 0 or not (host_ep_dir / "result.json").is_file():
        host_ep_dir.mkdir(parents=True, exist_ok=True)
        err = (proc.stderr or proc.stdout or cp_proc.stderr or f"exit {proc.returncode}").strip()
        (host_ep_dir / "result.json").write_text(
            json.dumps(
                {
                    "outcome": "runtime_error",
                    "trace_status": "RUNTIME_ERROR",
                    "model_name": model_name,
                    "episode_id": ep_id,
                    "episode_spec": ep,
                    "error_type": "DockerExecError",
                    "error_message": err,
                },
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )
        return ep_id, "runtime_error"

    if proc.returncode == 3:
        return ep_id, "runtime_error"
    if proc.returncode != 0:
        return ep_id, f"error({proc.returncode})"
    return ep_id, "ok"


def _compute_metrics_host(host_ep_dir, matrix_path, episode_id, model_name):
    proc = subprocess.run(
        [
            _host_python(),
            str(HERE / "metrics.py"),
            str(host_ep_dir),
            "--matrix", str(matrix_path),
            "--episode-id", episode_id,
            "--model-name", model_name,
            "--write",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _render_episodes_host(episode_dirs, *, force=False):
    if not episode_dirs:
        return
    cmd = [_host_python(), str(HERE / "render_replay.py"), *[str(p) for p in episode_dirs]]
    if force:
        cmd.append("--force")
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    subprocess.run(cmd, env=env, check=True)


def _write_summary_csv(path, rows, model_dir):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            ep_mp4 = model_dir / "episodes" / row["episode_id"] / "replay.mp4"
            rel_mp4 = str(ep_mp4.relative_to(model_dir)) if ep_mp4.is_file() else ""
            writer.writerow(
                {
                    "model": row["model"],
                    "panel": row["panel"],
                    "episode_id": row["episode_id"],
                    "seed": row["seed"],
                    "course": row["course"],
                    "step_height_cm": row["step_height_cm"],
                    "step_depth_cm": row["step_depth_cm"],
                    "expected_steps": row["expected_steps"],
                    "perturbation": row["perturbation"],
                    "completion": row["completion"],
                    "pass_rate": _fmt(row["pass_rate"], 4),
                    "edge_violation_rate": _fmt(row["edge_violation_rate"], 6),
                    "mean_feet_slide": _fmt(row["mean_feet_slide"], 6),
                    "mean_action_rate": _fmt(row["mean_action_rate"], 6),
                    "peak_torque_ratio": _fmt(row["peak_torque_ratio"], 6),
                    "termination_reason": row["termination_reason"],
                    "passed_steps": _fmt(row["passed_steps"]),
                    "strict_hold_ticks": row["strict_hold_ticks"],
                    "sim_time_s": _fmt(row["sim_time_s"], 3),
                    "effective_friction_min": _fmt(row["effective_friction_min"], 4),
                    "effective_friction_max": _fmt(row["effective_friction_max"], 4),
                    "depth_delay_exposures": row["depth_delay_exposures"],
                    "raw_outcome": row["raw_outcome"],
                    "video_mp4": rel_mp4,
                }
            )


def _write_compare_report(path, all_model_rows, model_infos, panels_present):
    report_rows = []
    panel_groups = [p for p in PANEL_ORDER if p in panels_present] + ["ALL"]
    for panel in panel_groups:
        for model_name, rows in all_model_rows:
            subset = rows if panel == "ALL" else [r for r in rows if r["panel"] == panel]
            if not subset:
                continue
            n_total = len(subset)
            n_runtime = sum(1 for r in subset if r["termination_reason"] == "runtime_error")
            n_valid = n_total - n_runtime
            completions = sum(int(r["completion"]) for r in subset)
            minfo = model_infos.get(model_name) or {}
            inner = minfo.get("model_info") or {}
            report_rows.append(
                {
                    "panel": panel,
                    "model": model_name,
                    "episodes": n_total,
                    "valid_episodes": n_valid,
                    "runtime_errors": n_runtime,
                    "completions": completions,
                    "completion_rate": _fmt(completions / n_total if n_total else None, 4),
                    "mean_pass_rate": _fmt(_mean_non_none([r["pass_rate"] for r in subset]), 4),
                    "mean_edge_violation_rate": _fmt(_mean_non_none([r["edge_violation_rate"] for r in subset]), 6),
                    "edge_na_count": sum(1 for r in subset if r["edge_violation_rate"] is None),
                    "mean_feet_slide": _fmt(_mean_non_none([r["mean_feet_slide"] for r in subset]), 6),
                    "feet_slide_na_count": sum(1 for r in subset if r["mean_feet_slide"] is None),
                    "mean_action_rate": _fmt(_mean_non_none([r["mean_action_rate"] for r in subset]), 6),
                    "mean_peak_torque_ratio": _fmt(_mean_non_none([r["peak_torque_ratio"] for r in subset]), 6),
                    "max_peak_torque_ratio": _fmt(_max_non_none([r["peak_torque_ratio"] for r in subset]), 6),
                    "n_complete": sum(1 for r in subset if r["termination_reason"] == "complete"),
                    "n_fall": sum(1 for r in subset if r["termination_reason"] == "fall"),
                    "n_course_exit": sum(1 for r in subset if r["termination_reason"] == "course_exit"),
                    "n_hardware_limit": sum(1 for r in subset if r["termination_reason"] == "hardware_limit"),
                    "n_deadline": sum(1 for r in subset if r["termination_reason"] == "deadline"),
                    "n_runtime_error": n_runtime,
                    "encoder_sha256": inner.get("encoder_sha256", "NA"),
                    "actor_sha256": inner.get("actor_sha256", "NA"),
                    "io_verified": str(bool(minfo.get("io_verified", False))),
                }
            )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARE_COLUMNS)
        writer.writeheader()
        for row in report_rows:
            writer.writerow(row)
    return report_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        metavar="NAME=PATH",
        help="policy specs, e.g. ppo50=./models/ppo50 gpu0=./models/gpu0_best gpu1=./models/gpu1_latest",
    )
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--panels", nargs="*", help="optional subset of panels to run (A, B, C-1, C-2)")
    parser.add_argument("--episodes", nargs="*", help="optional subset of episode_ids to run")
    parser.add_argument("--render-panel", nargs="*", default=[], help="render MP4 from recorded states for panel(s), e.g. --render-panel A")
    parser.add_argument("--render-failures", action="store_true", help="render MP4 from recorded states for all failed episodes")
    parser.add_argument("--force-render", action="store_true", help="re-render MP4 even if cached replay.mp4 exists")
    parser.add_argument("--reuse-existing", action="store_true", help="reuse existing verified episode rollouts if model SHA-256 matches")
    parser.add_argument("--render-only", action="store_true", help="skip physics execution; only recompute CSVs and render requested replays")
    parser.add_argument("--workers", type=int, default=4, help="parallel episode workers inside Docker container")
    parser.add_argument("--container", default=DEFAULT_CONTAINER)
    args = parser.parse_args()

    models = _parse_models(args.models)
    matrix_path = args.matrix.resolve()
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    episodes = list(matrix["episodes"])

    if args.panels:
        wanted_panels = _expand_panels(args.panels)
        episodes = [e for e in episodes if e["panel"] in wanted_panels]
    if args.episodes:
        wanted_ids = list(args.episodes)
        by_id = {e["episode_id"]: e for e in matrix["episodes"]}
        missing = [eid for eid in wanted_ids if eid not in by_id]
        if missing:
            raise ValueError(f"Unknown episode_id(s): {missing}")
        episodes = [by_id[eid] for eid in wanted_ids]
    if not episodes:
        raise ValueError("No episodes selected")

    render_panels = _expand_panels(args.render_panel)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stage_dir = f"/tmp/g1-local-eval/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    staged = False
    all_model_rows = []
    model_infos = {}

    try:
        if not args.render_only:
            _check_container_running(args.container)
            _stage_runtime(args.container, stage_dir, matrix_path)
            staged = True

        for model_name, host_model_dir in models:
            model_out_dir = output_dir / model_name
            episodes_root = model_out_dir / "episodes"
            episodes_root.mkdir(parents=True, exist_ok=True)

            if args.render_only:
                info_path = model_out_dir / "model_info.json"
                inspection = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {"ok": True, "io_verified": False}
            else:
                print(f"\n=== [{model_name}] Inspecting ONNX model: {host_model_dir} ===", flush=True)
                inspection = _stage_and_inspect_model(args.container, stage_dir, model_name, host_model_dir)
                (model_out_dir / "model_info.json").write_text(
                    json.dumps(inspection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            model_infos[model_name] = inspection

            if not inspection.get("ok"):
                print(
                    f"  [RUNTIME_ERROR] Model load/verification failed for {model_name}: "
                    f"{inspection.get('error_type')}: {inspection.get('error')}",
                    flush=True,
                )
                rows = []
                for ep in episodes:
                    ep_dir = episodes_root / ep["episode_id"]
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    (ep_dir / "result.json").write_text(
                        json.dumps(
                            {
                                "outcome": "runtime_error",
                                "trace_status": "RUNTIME_ERROR",
                                "model_name": model_name,
                                "episode_id": ep["episode_id"],
                                "episode_spec": ep,
                                "error_type": inspection.get("error_type", "ModelLoadError"),
                                "error_message": inspection.get("error", "Model inspection failed"),
                            },
                            indent=2,
                            ensure_ascii=False,
                        ) + "\n",
                        encoding="utf-8",
                    )
                    rows.append(_compute_metrics_host(ep_dir, matrix_path, ep["episode_id"], model_name))
                _write_summary_csv(model_out_dir / "summary.csv", rows, model_out_dir)
                all_model_rows.append((model_name, rows))
                continue

            minfo = inspection.get("model_info") or {}
            if minfo:
                print(
                    f"  encoder SHA-256: {minfo['encoder_sha256'][:16]}... "
                    f"actor SHA-256: {minfo['actor_sha256'][:16]}... I/O verified={minfo['io_verified']}",
                    flush=True,
                )

            if not args.render_only:
                print(f"=== [{model_name}] Running {len(episodes)} episodes (workers={args.workers}) ===", flush=True)
                with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                    futures = {
                        pool.submit(
                            _run_single_episode,
                            args.container,
                            stage_dir,
                            model_name,
                            ep,
                            episodes_root / ep["episode_id"],
                            reuse_existing=args.reuse_existing,
                            model_info=minfo,
                        ): ep
                        for ep in episodes
                    }
                    done = 0
                    for fut in as_completed(futures):
                        ep = futures[fut]
                        ep_id, status = fut.result()
                        done += 1
                        print(f"  [{done:2d}/{len(episodes)}] {model_name} / {ep_id}: {status}", flush=True)

            # Compute all 7 physical metrics on host from recorded traces.
            rows = []
            for ep in episodes:
                ep_dir = episodes_root / ep["episode_id"]
                rows.append(_compute_metrics_host(ep_dir, matrix_path, ep["episode_id"], model_name))

            # Render requested videos from recorded states ONLY (no physics re-execution).
            to_render = []
            for row in rows:
                if row["termination_reason"] == "runtime_error":
                    continue
                ep_dir = episodes_root / row["episode_id"]
                if not (ep_dir / "replay.npz").is_file() or not (ep_dir / "scene.mjb").is_file():
                    continue
                want_panel = row["panel"] in render_panels
                want_fail = args.render_failures and (int(row["completion"]) == 0)
                if want_panel or want_fail:
                    to_render.append(ep_dir)
            if to_render:
                print(f"=== [{model_name}] Rendering {len(to_render)} replay MP4(s) from recorded states ===", flush=True)
                _render_episodes_host(to_render, force=args.force_render)

            _write_summary_csv(model_out_dir / "summary.csv", rows, model_out_dir)
            all_model_rows.append((model_name, rows))

    finally:
        if staged:
            _cleanup_stage(args.container, stage_dir)

    panels_present = {e["panel"] for e in episodes}
    compare_path = output_dir / "compare_report.csv"
    report_rows = _write_compare_report(compare_path, all_model_rows, model_infos, panels_present)

    print("\n=== Comparison Report (compare_report.csv) ===")
    print(f"{'panel':<6} {'model':<14} {'comp':<7} {'pass':<7} {'edge':<8} {'slide':<8} {'actRate':<8} {'pkTrq':<7} {'terms'}")
    for r in report_rows:
        terms = f"C:{r['n_complete']} F:{r['n_fall']} E:{r['n_course_exit']} H:{r['n_hardware_limit']} D:{r['n_deadline']} R:{r['n_runtime_error']}"
        print(
            f"{r['panel']:<6} {r['model']:<14} {r['completions']}/{r['episodes']:<5} "
            f"{r['mean_pass_rate']:<7} {r['mean_edge_violation_rate']:<8} {r['mean_feet_slide']:<8} "
            f"{r['mean_action_rate']:<8} {r['mean_peak_torque_ratio']:<7} {terms}"
        )
    print(f"\nSaved: {compare_path}")


if __name__ == "__main__":
    main()
