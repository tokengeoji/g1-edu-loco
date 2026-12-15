import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from initial_exposure import frozen_camera, digest

class Eye:
    num_envs=2
    device="cpu"
    def __init__(self,offset):
        self.offset=offset
    def read(self,sim,pose):
        image=torch.full((2,3,4),float(self.offset))
        image[0,0,0]=float("nan")
        return image.clone(),dict(left_axial_m=image.clone(),right_axial_m=image.clone(),valid_pixels=torch.tensor([11,12]),
                                   dense_intrinsics=torch.eye(3).expand(2,-1,-1),scene_pose_readback_w=pose.clone())

with TemporaryDirectory() as folder:
    os.environ["G1_MATCHED_RESET_FOLDER"]=folder
    os.environ["G1_MATCHED_ARM"]="parent311"
    cam=frozen_camera(Eye)
    pose=torch.ones(2,7)
    baseline,_=cam(0.).read(None,pose)
    original_hash=digest(Path(folder)/"common-reset.npz")
    for p in ("adaptive315","legacy315"):
        os.environ["G1_MATCHED_ARM"]=p
        a=cam(0.) if p=="legacy315" else cam(1.)
        image,_=a.read(None,pose)
        assert np.array_equal(image,baseline,equal_nan=True)
        second,_=a.read(None,pose)
        assert bool(torch.all(second[1]==(0. if p=="legacy315" else 1.)))
        j=json.loads((Path(folder)/(p+"-reset.json")).read_text())
        assert j["native_bit_identical_lanes"]["left_axial_m"]==(2 if p=="legacy315" else 0)
    os.environ["G1_MATCHED_ARM"]="parent311"
    repeated,_=cam(3.).read(None,pose)
    assert digest(Path(folder)/"common-reset.npz")==original_hash
    assert np.array_equal(repeated,baseline,equal_nan=True)
    try:
        cam(0.).read(None,pose+1)
    except AssertionError:
        print("different stereo / same geometry restored at first exposure only; native match, immutable retry, and pose mismatch verified")
    else:
        raise RuntimeError("Unexpected matching camera pose")
