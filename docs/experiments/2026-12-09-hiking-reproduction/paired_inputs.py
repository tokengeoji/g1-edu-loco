# Author: Codex (IIC)
"""Locate the first numerical divergence in trajectories from pre-registered single-factor pairs."""
import argparse
import csv
from pathlib import Path

import numpy as np


def compare(a,b,label):
    rows=[]
    for file,time,keys in (
        ("depth_frames","exposure_s",("raw_axial_m","processed")),
        ("policy_steps","time_s",("normalized_body","encoder_input","embedding","action")),
        ("commands","time_s",("applied_target_rad",)),
        ("physics_steps","time_pre_s",("torque_requested_nm",)),
        ("physics_steps","time_post_s",("q_post_rad","dq_post_rad_s","foot_clearance_m"))):
        with np.load(a/(file+".npz")) as aa,np.load(b/(file+".npz")) as bb:
            at,bt=aa[time],bb[time]
            n=min(len(at),len(bt))
            np.testing.assert_allclose(at[:n],bt[:n],rtol=0,atol=1e-10)
            for key in keys:
                u,v=aa[key][:n],bb[key][:n]
                same_valid=np.isfinite(u)&np.isfinite(v)
                mask_changed=(np.isfinite(u)!=np.isfinite(v)).reshape(n,-1).sum(axis=1)
                diff=np.where(same_valid,np.abs(u-v),0.).reshape(n,-1)
                changed=(diff>1e-7).sum(axis=1)
                indices=np.flatnonzero(changed+mask_changed)
                i=int(indices[0]) if len(indices) else None
                rows.append(dict(pair=label,control_id=a.name,variant_id=b.name,array=key,
                                 first_diff_s=at[i] if i is not None else None, common_rows=n,
                                 changed_finite_elements=int(changed[i]) if i is not None else 0,
                                 validity_changes=int(mask_changed[i]) if i is not None else 0,
                                 max_abs_diff_on_common_finite=diff[i].max() if i is not None else 0.,
                                 abs_tolerance=1e-7))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("matrix",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args()
    m0=args.matrix/"M0";m4=args.matrix/"M4"
    pairs=[(m0/"M0-stairs05-v050-r1",m0/f"M0-stairs{h}-v050-r1",f"height-05-{h}") for h in ("075","10","12","15")]
    pairs.extend((m4/f"M4-h{h}-base",m4/f"M4-h{h}-{s}",f"{s}-{h}") for h in ("050","150") for s in ("delay","knee"))
    rows=[row for a,b,k in pairs for row in compare(a,b,k)]
    with args.out.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)

if __name__=="__main__":
    main()
