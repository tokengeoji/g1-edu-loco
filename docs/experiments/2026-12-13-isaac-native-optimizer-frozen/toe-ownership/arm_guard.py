"""Run the guarded frozen experiment after the CPU queue admits it."""
import json
import os
import sys
from pathlib import Path
from simulation.isaaclab.stair_entry_bilateral_guard import MODE
from simulation.isaaclab.stair_entry_recovery_panel import digest,run,score

root=Path(__file__).resolve().parent
base=root.parent
seed=int(sys.argv[1]) if len(sys.argv)>1 else 31001
assert seed in (31001,71173,805219)
for n in ("prefix-311-31001.json","prefix-heldout-311-71173.json"):
    gate=json.loads((root/n).read_bytes())["counts"]
    assert gate["changed"]>0 and gate["new_owner_contact_free"]==gate["prior_owner_loaded"]==gate["changed"]
    assert gate["unsafe_witness"]==0 and gate["low_airborne_within_issued_interval"]==0
pin=json.loads((base/"pins/parent311.json").read_text())
assert digest(Path(pin["path"]))==pin["sha256"]
os.environ["G1_MATCHED_RESET_FOLDER"]=str(base/str(seed)/"reset")
os.environ["G1_MATCHED_ARM"]="bilateral-toe-owner"
out=root/{31001:"physical",71173:"physical-replication",805219:"physical-prospective"}[seed]
out.mkdir(exist_ok=True)
p=out/"receipt-path.txt"
if p.exists():
    receipt=Path(p.read_text().strip())
else:
    receipt=run(out,Path(pin["path"]),pin["sha256"],MODE,seed)
    p.write_text(str(receipt)+"\n")
(out/"score.json").write_text(json.dumps(score(receipt),indent=2,allow_nan=False)+"\n")
