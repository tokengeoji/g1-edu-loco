"""Offline evidence checks for ./run_isaac_live.sh --batch. Only stdlib is required."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isaac_comparison import EPISODES, MODELS, write_comparison

RESULTS = ROOT / "results"
CSV = RESULTS / "isaac_vs_mujoco.csv"


def verify():
    with CSV.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["episode_id"], r["model"]) for r in rows] == list(itertools.product(EPISODES, MODELS))
    assert len({(r["isaac_commit"], r["isaac_engine_profile"]) for r in rows}) == 1
    digests = {m: hashlib.sha256((ROOT / "checkpoints" / f"{m}.pt").read_bytes()).hexdigest()
               for m in MODELS if m != "public_stair"}
    for r in rows:
        eid, model = r["episode_id"], r["model"]
        d = json.loads((RESULTS / "isaac" / model / (eid + ".json")).read_text())
        assert d["isaac_sim"].startswith("5.1.0") and d["isaac_lab"] == "2.3.0"
        assert d["engine_profile"] in ("fixed-mujoco", "fixed-mujoco-stereo-raycast")
        assert d["motor_delay_ticks"] == 0
        assert d["material_checked"] and d["depth_delivery_checked"]
        assert d["clocks_hz"] == [500, 50, 30]
        if model in digests:
            assert d["source"] == {"sha256": digests[model], "update": 100}
        else:
            for filename, expected in d["source"]["sha256"].items():
                assert hashlib.sha256((ROOT / "models" / model / filename).read_bytes()).hexdigest() == expected
        geom, scene, lane = d["collider_geometry"], d["scene"], d["rollout"]
        assert geom["source"] == "enabled_usd_collision_cubes"
        assert geom["tread_count"] == d["expected_steps"]
        for x in geom["ascent_rises_m"] + geom["descent_drops_m"]:
            assert math.isclose(x, d["step_height_m"], abs_tol=1e-4)
        for x in geom["tread_depth_range_m"]:
            assert math.isclose(x, d["step_depth_m"], abs_tol=1e-4)
        assert lane["slot"] == EPISODES.index(eid) and lane["gait_rule_id"] == "sequential-stairs"
        assert lane["accepted_ticks"] == round(500 * d["sim_time_s"]) > 0
        assert scene["engine_ticks"] >= lane["accepted_ticks"]
        assert abs(scene["depth_exposures"] - scene["engine_ticks"] * .06) <= 1
        assert [v["tick"] for v in scene["cameras_at_start"]] == [0, 17, 34]
        assert all(0 < v["valid_pixels"][lane["slot"]] <= 64 * 36 for v in scene["cameras_at_start"])
        assert (d["completion"] == 1) == (d["strict_hold_ticks"] == 500) == (lane["outcome"] == "complete")
        assert d["passed_steps"] == lane["support"]["max_step_reached"]
        assert d["edge_count"] == lane["support"]["edge_feet"]
        assert d["support_count"] == lane["support"]["support_feet"]
    with TemporaryDirectory() as td:
        assert write_comparison(output=Path(td) / "comparison.csv").read_bytes() == CSV.read_bytes()
    for model in MODELS:
        subset = [r for r in rows if r["model"] == model]
        for engine in ("isaac", "mujoco"):
            completed = sum(int(r[f"{engine}_completion"]) for r in subset)
            steps = sum(float(r[f"{engine}_pass_rate"]) for r in subset) / len(subset)
            print(f"{model:14s} {engine:7s} {completed}/8  mean pass {steps:7.2%}")
    print("Verified 24 rollouts and CSV")


if __name__ == "__main__":
    verify()
