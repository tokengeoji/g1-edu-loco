# Author: Codex (IIC)
"""Check whether the content audit rejects four one-value mutations in disposable copies."""
import argparse
import hashlib
import json
import shutil
import tempfile
import traceback
from pathlib import Path

import numpy as np
from audit import audit_one, jobs_for


def change_array(folder, trial):
    stem, field, index, delta = trial
    p = folder / (stem + ".npz")
    with np.load(p) as a:
        data = dict(a.items())
    if field == "raw_axial_m":
        # A valid world pixel outside the encoder crop: blur/history alone cannot see this mutation.
        valid = (data["visible_geom_id"][0,:18] >= 0) & (data["visible_geom_id"][0,:18] < 7)
        valid &= (data[field][0,:18] > .31) & (data[field][0,:18] < 2.99)
        loc = np.argwhere(valid)[0]
        index = (0, int(loc[0]), int(loc[1]))
    old = float(data[field][index])
    data[field][index] += delta
    np.savez_compressed(p, **data)
    return p, field, list(index), old, float(data[field][index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cohort, original, rec, files, ref = next(jobs_for(args.runs, "base"))
    cases = [("depth_frames","raw_axial_m",(),.002),
             ("physics_steps","q_post_rad",(80,12),.01),
             ("policy_steps","action",(-1,3),.05),
             ("state","q_rad",(1,0),.01)]
    report = []
    for trial in cases:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / original.name
            shutil.copytree(original, folder)
            if trial[0] != "state":
                path, field, idx, old, new = change_array(folder, trial)
            else:
                path = folder / "state/samples.jsonl"
                rows = path.read_text().splitlines()
                sample = json.loads(rows[1])
                old = sample["joints"][0]["q_rad"]
                sample["joints"][0]["q_rad"] += trial[3]
                new = sample["joints"][0]["q_rad"]
                rows[1] = json.dumps(sample)
                path.write_text("\n".join(rows)+"\n")
                field, idx = trial[1], list(trial[2])
            relative = path.relative_to(folder).as_posix()
            current_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            assert current_sha != files[relative][1]
            # Supply the scratch file's new hash to exercise content checks beyond hash matching.
            scratch_hashes = dict(files)
            scratch_hashes[relative] = (path.stat().st_size, current_sha)
            try:
                audit_one((cohort, folder, rec, scratch_hashes, ref))
            except (AssertionError, ValueError) as error:
                frames = traceback.extract_tb(error.__traceback__)
                source = [f for f in frames if Path(f.filename).name in ("audit.py","audit_lab.py","check_episode.py")][-1]
                report.append(dict(file=relative, field=field, indices=idx, before=old, after=new,
                                   digest_changed=True, rejected_after_rehash=True,
                                   check=Path(source.filename).name+"."+source.name, assertion=source.line))
            else:
                raise ValueError(f"Missed {trial}")
    with args.output.open("x") as out:
        json.dump(dict(diagnostic_only=True, source_episode=original.name, cases=report), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
