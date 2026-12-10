# Author: Codex (IIC)
"""Run the preregistered guarded G1 stair-descent matrix and its paired controls."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from simulation.policy.reproduction_matrix import Trial, XML, lateral, run_stage, write_json

HEIGHTS_MM = (50, 55, 60, 65, 70, 75, 100, 120, 150)
BASE = "e658b3e0eeceadb3c587225d9ea3406199df936f"


def register():
    controls = [Trial("ascent-control", "up-reference", .05, seed=1000, y=lateral(1000), hold=1.)]
    smoke = [Trial("smoke", f"repeat-{mm:03d}-{tag}", mm / 1000, seed=1000, y=lateral(1000), hold=1.)
             for mm in (50, 150) for tag in ("a", "b")]
    descents = [Trial("descent", f"down-h{mm:03d}-s{seed}", mm / 1000, seed=seed, y=lateral(seed), hold=1.)
                for mm in HEIGHTS_MM for seed in range(1000, 1010)]
    write_json(HERE / "plan.json", dict(registered_utc=datetime.now(timezone.utc).isoformat(),
               base_git_revision=BASE, terrain_by_stage={"ascent-control": "stairs", "smoke": "stairs_down",
                                                         "descent": "stairs_down"},
               width_m=1.30, duration_s=12, formal_n=90, trials=[asdict(r) for r in controls + smoke + descents]))


def source_snapshot(out):
    files = [p for tree in ("simulation", "src") for p in (ROOT / tree).rglob("*.py")
             if "vendor" not in p.parts and ".venv" not in p.parts]
    files += [Path(__file__).resolve()]
    digests = {}
    with ZipFile(out / "code.zip", "x", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            key = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            bundle.writestr(key, data)
            digests[key] = hashlib.sha256(data).hexdigest()
    stamp = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    write_json(out / "code.json", dict(base_git_revision=BASE, modified_source_sha256=stamp, files=digests))
    return BASE + "+source-sha256:" + stamp


def compare(a, b):
    """Full numeric arrays, action clocks and physical trajectory must be identical."""
    fields = []
    for stem in ("depth_frames", "policy_steps", "commands", "physics_steps"):
        with np.load(a / f"{stem}.npz") as first, np.load(b / f"{stem}.npz") as second:
            if not set(first.files) <= set(second.files):
                raise ValueError(f"Missing trace fields in {b}/{stem}")
            for key in first.files:
                if key in ("run_id", "episode_id"):
                    assert first[key].item() == a.name and second[key].item() == b.name
                else:
                    np.testing.assert_array_equal(first[key], second[key], err_msg=f"{stem}.{key}")
                    fields.append(f"{stem}.{key}")
    assert (a / "trajectory.csv").read_bytes() == (b / "trajectory.csv").read_bytes()
    outcomes = [json.loads((path / "result.json").read_text()) for path in (a, b)]
    for key in ("outcome", "sim_time_s", "hardware_limits", "landing_first_reached_s", "continuous_stopped_s"):
        assert outcomes[0][key] == outcomes[1][key]
    return dict(first=a.name, repeat=b.name, fields=fields, outcome=outcomes[0]["outcome"],
                stop_s=outcomes[0]["sim_time_s"], trajectory_csv_identical=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ascent-reference", type=Path)
    parser.add_argument("--xml", type=Path, default=XML)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.register:
        register()
        return
    if args.output is None or args.checkpoint is None or not args.ascent_reference or args.workers < 1:
        parser.error("supply a fresh output directory, checkpoint, ascent reference and positive worker count")
    plan = (HERE / "plan.json").read_bytes()
    spec = json.loads(plan)
    plan_id = hashlib.sha256(plan).hexdigest()
    rows = [Trial(**r) for r in spec["trials"]]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_bytes(plan)
    args.source_commit = source_snapshot(args.output)
    for stage in ("ascent-control", "smoke"):
        run_stage([r for r in rows if r.stage == stage], args, plan_id, spec["terrain_by_stage"][stage])
    parity = [compare(args.ascent_reference, args.output / "ascent-control/up-reference")]
    for mm in (50, 150):
        prefix = args.output / "smoke" / f"repeat-{mm:03d}"
        parity.append(compare(prefix.with_name(prefix.name + "-a"), prefix.with_name(prefix.name + "-b")))
    write_json(args.output / "control-parity.json", parity)
    run_stage([r for r in rows if r.stage == "descent"], args, plan_id, "stairs_down")


if __name__ == "__main__":
    main()
