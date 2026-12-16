#!/usr/bin/env python3
"""Generate and validate the fixed 37-episode G1 stair evaluation matrix (eval_matrix.json)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

COMMON_CONDITIONS = {
    "mujoco_version": "3.2.3",
    "physics_hz": 500,
    "physics_dt_s": 0.002,
    "policy_hz": 50,
    "policy_dt_s": 0.02,
    "policy_mode": "deterministic",
    "depth_hz": 30,
    "robot_xml": "g1_29dof.xml",
    "width_m": 1.30,
    "default_approach_m": 0.85,
    "initial_stop_s": 1.0,
    "speed_m_s": 0.50,
    "landing_hold_s": 1.0,
    "landing_hold_ticks_500hz": 500,
    "time_limit_4step_s": 12.0,
    "time_limit_8step_s": 24.0,
    "lidar_used": False,
    "external_assist": False,
    "mid_episode_reset": False,
    "hardware_limits_enforced": True,
}

TERRAIN_MAP = {
    "up": "stairs",
    "down": "stairs_down",
    "continuous": "stairs_up_down",
}


def make_episode(
    *,
    episode_id,
    panel,
    panel_label,
    seed,
    course,
    step_height_cm,
    step_depth_cm,
    perturbation,
    approach_m=0.85,
    initial_y_m=0.0,
    initial_yaw_deg=0.0,
    terrain_friction=1.0,
    depth_delay_exposures=0,
):
    steps_per_flight = 4
    expected_steps = 8 if course == "continuous" else 4
    seconds = 24.0 if course == "continuous" else 12.0
    return {
        "episode_id": episode_id,
        "panel": panel,
        "panel_label": panel_label,
        "seed": seed,
        "course": course,
        "terrain": TERRAIN_MAP[course],
        "step_height_cm": step_height_cm,
        "step_depth_cm": step_depth_cm,
        "step_height_m": round(step_height_cm / 100.0, 4),
        "step_depth_m": round(step_depth_cm / 100.0, 4),
        "steps_per_flight": steps_per_flight,
        "expected_steps": expected_steps,
        "width_m": 1.30,
        "approach_m": round(approach_m, 4),
        "initial_y_m": round(initial_y_m, 4),
        "initial_yaw_deg": float(initial_yaw_deg),
        "initial_knee_offset_rad": 0.0,
        "terrain_friction": float(terrain_friction),
        "depth_delay_exposures": int(depth_delay_exposures),
        "depth_delay_ticks": 0,
        "initial_stop_s": 1.0,
        "speed_m_s": 0.50,
        "landing_hold_s": 1.0,
        "seconds": seconds,
        "perturbation": perturbation,
    }


def build_matrix():
    episodes = []

    # Panel A: 실전 타깃 (10개) - 17cm x 33cm, 4단 상·하행 x 5진입
    panel_a_entries = [
        ("center", "center", 0.0, 0.0),
        ("y_p10cm", "y_+10cm", 0.10, 0.0),
        ("y_m10cm", "y_-10cm", -0.10, 0.0),
        ("yaw_p8deg", "yaw_+8deg", 0.0, 8.0),
        ("yaw_m8deg", "yaw_-8deg", 0.0, -8.0),
    ]
    seed = 1001
    for course in ("up", "down"):
        for slug, label, y_m, yaw_deg in panel_a_entries:
            episodes.append(
                make_episode(
                    episode_id=f"A_{course}_17x33_{slug}",
                    panel="A",
                    panel_label="실전 타깃 (17x33cm, 5진입)",
                    seed=seed,
                    course=course,
                    step_height_cm=17,
                    step_depth_cm=33,
                    perturbation=label,
                    initial_y_m=y_m,
                    initial_yaw_deg=yaw_deg,
                )
            )
            seed += 1

    # Panel B: GPU 1 지형 (9개) - 14x30, 19x29, 24x28cm x 상행·하행·연속 4+4단
    seed = 2001
    for h_cm, d_cm in ((14, 30), (19, 29), (24, 28)):
        for course in ("up", "down", "continuous"):
            c_slug = "cont" if course == "continuous" else course
            episodes.append(
                make_episode(
                    episode_id=f"B_{c_slug}_{h_cm}x{d_cm}",
                    panel="B",
                    panel_label="GPU 1 지형 (상·하행·연속 8단)",
                    seed=seed,
                    course=course,
                    step_height_cm=h_cm,
                    step_depth_cm=d_cm,
                    perturbation="nominal",
                )
            )
            seed += 1

    # Panel C-1: 미학습 치수 (6개) - 16x31, 18x27, 20x32cm x 상행·하행
    seed = 3001
    for h_cm, d_cm in ((16, 31), (18, 27), (20, 32)):
        for course in ("up", "down"):
            episodes.append(
                make_episode(
                    episode_id=f"C1_{course}_{h_cm}x{d_cm}",
                    panel="C-1",
                    panel_label="미학습 치수 (상·하행)",
                    seed=seed,
                    course=course,
                    step_height_cm=h_cm,
                    step_depth_cm=d_cm,
                    perturbation="unseen_dim",
                )
            )
            seed += 1

    # Panel C-2: 17x33 단일 교란 (12개, 에피소드당 변수 1개만 변경)
    c2_perturbations = [
        ("low_friction", "low_friction_0.5", {"terrain_friction": 0.5}),
        ("approach_p15cm", "approach_+15cm", {"approach_m": 1.00}),
        ("approach_m15cm", "approach_-15cm", {"approach_m": 0.70}),
        ("yaw_p10deg", "yaw_+10deg", {"initial_yaw_deg": 10.0}),
        ("yaw_m10deg", "yaw_-10deg", {"initial_yaw_deg": -10.0}),
        ("depth_delay_1f", "depth_delay_1f_30hz", {"depth_delay_exposures": 1}),
    ]
    seed = 4001
    for slug, label, overrides in c2_perturbations:
        for course in ("up", "down"):
            episodes.append(
                make_episode(
                    episode_id=f"C2_{course}_17x33_{slug}",
                    panel="C-2",
                    panel_label="17x33 단일 교란",
                    seed=seed,
                    course=course,
                    step_height_cm=17,
                    step_depth_cm=33,
                    perturbation=label,
                    **overrides,
                )
            )
            seed += 1

    validate_matrix(episodes)
    return {
        "schema_version": 1,
        "total_episodes": len(episodes),
        "panel_counts": {
            "A": sum(1 for e in episodes if e["panel"] == "A"),
            "B": sum(1 for e in episodes if e["panel"] == "B"),
            "C-1": sum(1 for e in episodes if e["panel"] == "C-1"),
            "C-2": sum(1 for e in episodes if e["panel"] == "C-2"),
        },
        "common_conditions": COMMON_CONDITIONS,
        "episodes": episodes,
    }


def validate_matrix(episodes):
    assert len(episodes) == 37, f"Expected 37 episodes, got {len(episodes)}"
    ids = [e["episode_id"] for e in episodes]
    seeds = [e["seed"] for e in episodes]
    assert len(set(ids)) == 37, "Duplicate episode_id"
    assert len(set(seeds)) == 37, "Duplicate seed"
    counts = {p: sum(1 for e in episodes if e["panel"] == p) for p in ("A", "B", "C-1", "C-2")}
    assert counts == {"A": 10, "B": 9, "C-1": 6, "C-2": 12}, f"Unexpected panel counts: {counts}"

    # Verify Panel C-2 strictly changes exactly 1 variable per episode from 17x33 nominal baseline.
    baseline = {
        "approach_m": 0.85,
        "initial_y_m": 0.0,
        "initial_yaw_deg": 0.0,
        "terrain_friction": 1.0,
        "depth_delay_exposures": 0,
        "depth_delay_ticks": 0,
    }
    for ep in episodes:
        assert ep["depth_delay_ticks"] == 0, "50 Hz tick delay must always be 0"
        if ep["panel"] == "C-2":
            assert ep["step_height_cm"] == 17 and ep["step_depth_cm"] == 33
            changed = [k for k, v in baseline.items() if ep[k] != v]
            assert len(changed) == 1, f"{ep['episode_id']} changed {changed}, expected exactly 1 variable"


def main():
    matrix = build_matrix()
    out = HERE / "eval_matrix.json"
    out.write_text(json.dumps(matrix, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({matrix['total_episodes']} episodes: {matrix['panel_counts']})")


if __name__ == "__main__":
    main()
