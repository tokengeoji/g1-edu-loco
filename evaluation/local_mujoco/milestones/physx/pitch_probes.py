"""Extract the same 26 ankle probes from each pinned USD pitch link, without launching a simulation."""
from pxr import Usd
from pathlib import Path
import hashlib
import json
from simulation.isaaclab.stair_gpu_judge import ankle_samples
from simulation.isaaclab.stair_sequential import panel
from simulation.isaaclab.prepare_usd import LAYERS
p=next(Path('/workspace/unitree_model').rglob('g1_29dof_rev_1_0.usd'))
assert all(hashlib.sha256((p.parent/k).read_bytes()).hexdigest()==v for k,v in LAYERS.items())
s=Usd.Stage.Open(str(p))
out=dict(usd=LAYERS,samples=ankle_samples(s,str(s.GetDefaultPrim().GetPath()),'cpu').tolist())
for c in panel(1,2):
 out[c.kind]=dict(bounds=[c.start_bound,c.truth['landing_end_x_m'],c.half_width],edges=c._edges.tolist(),heights=c._heights.tolist())
print(json.dumps(out,allow_nan=False))
