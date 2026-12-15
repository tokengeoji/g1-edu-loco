import argparse
from hashlib import file_digest
import json
import os
import subprocess
import time
from pathlib import Path

from simulation.isaaclab.stair_entry_recovery_panel import run, score
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID, slip_report_valid

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def wait_for_gpu_slot():
    # VRAM is reported before newly launched Isaac processes allocate their cameras.
    # Yield to an existing evaluator through its whole launch and drain.
    quiet_since = None
    while True:
        occupied = False
        for path in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                argv = path.read_bytes().split(b"\0")
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if b"simulation.isaaclab.stair_width_evaluation" in argv:
                occupied = True
                break
        free = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
        if occupied or free < 12288:
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= 20.:
            return
        time.sleep(5.)


parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("seed", type=int)
parser.add_argument("label")
parser.add_argument("checkpoint", type=Path)
args = parser.parse_args()
out = args.root / str(args.seed) / args.label
out.mkdir(parents=True, exist_ok=True)
run_receipt = out / "receipt-path.txt"
if run_receipt.exists():
    receipt = Path(run_receipt.read_text().strip())
else:
    os.environ["G1_MATCHED_RESET_FOLDER"] = str(out.parent / "reset")
    os.environ["G1_MATCHED_ARM"] = args.label
    wait_for_gpu_slot()
    receipt = run(out, args.checkpoint, digest(args.checkpoint), "random-speed-entry-v3", args.seed)
    run_receipt.write_text(str(receipt)+"\n")
data = json.loads(receipt.read_text())
assert digest(receipt) == receipt.parent.name
assert data["gait_rule_id"] == MATERIAL_GAIT_RULE_ID and data["checkpoint_sha256"] == digest(args.checkpoint)
assert len({(l["course"],l["rise_m"],l["going_m"]) for l in data["lanes"]}) == 75
for lane in data["lanes"]:
    if lane["success"]:
        assert slip_report_valid(lane["support"],lane["accepted_ticks"])
result = score(receipt)
(out/"score.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
print(result["overall"],flush=True)
