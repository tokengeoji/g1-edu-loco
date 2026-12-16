#!/usr/bin/env python3
"""Validate the local U100 exports, recorded episodes and all eight comparison videos."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulation.policy.check_episode import validate

RESULTS = ROOT / "results"
MODELS = ["public_stair", "gpu0_u100", "gpu1_u100"]
EPISODES = [
    "A_up_17x33_center", "A_down_17x33_center", "B_up_14x30", "B_up_19x29",
    "B_up_24x28", "B_cont_14x30", "C2_down_17x33_low_friction", "C2_up_17x33_depth_delay_1f",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    probe = shutil.which("ffprobe") or Path.home() / "miniconda3/envs/g1-rpl-original-sim/bin/ffprobe"
    models = {}
    for name in MODELS:
        folder = ROOT / "models" / name
        models[name] = {f: sha(folder / "exported" / f) for f in ("actor.onnx", "0-depth_encoder.onnx")}
        if name == "public_stair":
            continue
        export = read(folder / "export.json")
        assert export["files"] == models[name] and export["opset_version"] == 17
        assert export["update"] == 100 and export["sha256"] == sha(ROOT / "checkpoints" / (name + ".pt"))
        for part in ("encoder", "actor", "end_to_end"):
            diffs = export["parity"][part + "_per_sample_diffs"]
            assert len(diffs) == 5 and all(0 <= d < 1e-5 for d in diffs)
        print(f"[OK] {name}: checkpoint, exports and 5 recorded parity checks")

    matrix = {s["episode_id"]: s for s in read(ROOT / "eval_matrix.json")["episodes"]}
    page = (RESULTS / "compare_gallery.html").read_text(encoding="utf-8")
    items, _ = json.JSONDecoder().raw_decode(page.split("const ITEMS = ", 1)[1])
    assert [it["episode_id"] for it in items] == EPISODES
    for it in items:
        ep = it["episode_id"]
        video = RESULTS / it["video"]
        info = read(video.with_suffix(".json"))
        assert (RESULTS / it["poster"]).is_file() and info["mp4_sha256"] == sha(video)
        assert info["models"] == [m["model"] for m in it["models"]] == MODELS
        assert info["episode_id"] == ep
        ends = []
        for row in it["models"]:
            name = row["model"]
            path = RESULTS / name / "episodes" / ep
            manifest = read(path / "manifest.json")
            assert manifest["episode_spec"] == matrix[ep] and manifest["model_name"] == name
            assert models[name].items() <= manifest["model_sha256"].items()
            assert sha(path / "replay.npz") == info["replay_signatures"][name]
            assert validate(path) == read(path / "checks.json")
            metrics = read(path / "metrics.json")
            assert metrics["termination_reason"] == row["termination_reason"] != "runtime_error"
            assert metrics["completion"] == row["completion"]
            edge = metrics["edge_violation_rate"]
            assert row["edge_violation_rate"] == ("NA" if edge is None else f"{edge*100:.1f}%")
            ends.append(metrics["sim_time_s"])
        stream = json.loads(subprocess.check_output([
            probe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-of", "json",
            "-show_entries", "stream=width,height,codec_name,pix_fmt,avg_frame_rate,nb_read_frames", video,
        ]))["streams"][0]
        assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
        assert (stream["width"], stream["height"], stream["avg_frame_rate"]) == (1920, 640, "25/1")
        assert int(stream["nb_read_frames"]) == info["frames"]
        assert abs(max(ends) - info["duration_s"]) < 1e-6
        assert 0 <= (info["frames"] - 1) / 25 - max(ends) < 0.04
        print(f"[OK] {ep}: 3 traces, metrics and {info['frames']} decoded frames")


if __name__ == "__main__":
    main()
