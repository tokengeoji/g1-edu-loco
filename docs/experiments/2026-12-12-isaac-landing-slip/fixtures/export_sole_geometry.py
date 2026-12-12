# Author: Codex (IIC)
import argparse
from isaacsim import SimulationApp
parser=argparse.ArgumentParser();parser.add_argument("--out",required=True)
args=parser.parse_args()
app=SimulationApp({"headless":True,"disable_viewport_updates":True,"multi_gpu":False,"max_gpu_count":1})
from pxr import Usd,UsdGeom,UsdPhysics
from pathlib import Path
from hashlib import sha256
import json,numpy as np
from simulation.isaaclab.prepare_usd import PREFIX,LAYERS
root=Path('/workspace/unitree_model')/PREFIX
hashes={k:sha256((root/k).read_bytes()).hexdigest() for k in LAYERS}
assert hashes==LAYERS
stage=Usd.Stage.Open(str(root/'g1_29dof_rev_1_0.usd'))
cache=UsdGeom.XformCache(); spec={}
for name in ('left_ankle_roll_link','right_ankle_roll_link'):
    link,=[p for p in stage.Traverse() if p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    inv=cache.GetLocalToWorldTransform(link).GetInverse()
    shapes=[]
    for p in Usd.PrimRange(link,Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():continue
        trans=np.array(cache.GetLocalToWorldTransform(p)*inv); typ=p.GetTypeName()
        size=UsdGeom.Sphere(p).GetRadiusAttr().Get() if typ=='Sphere' else UsdGeom.Cube(p).GetSizeAttr().Get()/2
        shapes.append(dict(path=str(p.GetPath()),kind=typ,linear=trans[:3,:3].tolist(),shift=trans[3,:3].tolist(),radius_or_halfsize=size))
    assert len(shapes)==6
    spec[name]=shapes
(Path(args.out)/'g1-sole-shapes.json').write_text(json.dumps(dict(layers=hashes,feet=spec),indent=2)+'\n')
app.close()
