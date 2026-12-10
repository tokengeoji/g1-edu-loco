# Author: Codex (IIC)
"""Exercise the installed g1 CLI on the registered first start and first complete low course."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from matrix import ENV, ROOT, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    root = args.raw.resolve()
    reports = root / "repeat"
    reports.mkdir()
    stage = json.loads((root/"stage-results.json").read_text())
    first, success = stage["records"][0], next(r for r in stage["records"] if r["outcome"]=="landing_stabilized")
    cli = Path(shutil.which("g1"))
    if sha(cli) != sha(ROOT/"simulation/mujoco/official/g1"):
        raise ValueError("Installed g1 wrapper differs from source")
    # Dedicated lab container originally has a symlink here, with no bind mounts or external users.
    # Switch its target atomically for the canonical wrapper's absolute rollout path, restore on exit.
    workspace = Path("/workspace/simulation")
    before = os.readlink(workspace)
    if before != "/tmp/hiking/simulation":
        raise ValueError("Unexpected workspace layout")
    tmp = workspace.with_name("continuous-stairs-simulation-symlink")
    rows = []
    try:
        tmp.symlink_to(ROOT/"simulation")
        tmp.replace(workspace)
        for r in (first, success) if first != success else (first,):
            reference = root/"episodes"/r["run_id"]
            base_result = json.loads((reference/"result.json").read_text())
            for mode in ("trace", "no-trace"):
                out = reports/mode/r["run_id"]
                out.parent.mkdir(exist_ok=True)
                cmd = r["command"][2:].copy()
                cmd[cmd.index("--output")+1] = str(out)
                if mode == "no-trace":
                    cmd.remove("--full-trace")
                command = ["g1", "stairs", "run", *cmd]
                with (out.parent/(out.name+".log")).open("x") as f:
                    subprocess.run(command, env=ENV, stdout=f, stderr=subprocess.STDOUT, check=True)
                result = json.loads((out/"result.json").read_text())
                for k in set(base_result) - {"session_opened_utc", "trace_status"}:
                    if result[k] != base_result[k]:
                        raise ValueError((r["run_id"], mode, k))
                files = ("trajectory.csv","depth_last8.npz","depth_approach.npz")
                if mode == "trace":
                    files += ("depth_frames.npz","policy_steps.npz","commands.npz","physics_steps.npz","contacts.csv")
                    if (reference/"rejected_step.json").exists():
                        files += ("rejected_step.json",)
                hashes = {name:sha(out/name) for name in files}
                if not all(h == sha(reference/name) for name,h in hashes.items()):
                    raise ValueError((r["run_id"], mode, "deterministic replay mismatch"))
                rows.append(dict(run_id=r["run_id"],mode=mode,outcome=result["outcome"],command=command,
                                 identical_sha256=hashes))
    finally:
        tmp.symlink_to(before)
        tmp.replace(workspace)
    write_json(reports/"receipt.json", dict(g1_sha256=sha(cli),restored_workspace_link=os.readlink(workspace),comparisons=rows))


if __name__=="__main__":
    main()
