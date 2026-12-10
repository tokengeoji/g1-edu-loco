# Author: Codex (IIC)
"""Link corrected-camera descent guards to the observed first tread, sensor input and applied action."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def inspect(folder, cohort):
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["camera"]["ray_query"] != "mj_ray":
        raise ValueError(f"Expected corrected camera in {folder}")
    if meta["outcome"] != "hardware_limit_exceeded":
        return []
    rejected = json.loads((folder / "rejected_step.json").read_text())
    with np.load(folder / "physics_steps.npz") as p, np.load(folder / "policy_steps.npz") as obs, np.load(folder / "commands.npz") as cmd:
        n = meta["accepted_steps"]
        assert n == rejected["physics_step"] and not p["accepted"][n]
        geom = p["contact_terrain_geom"]
        force = p["contact_wrench_local"][:, 0]
        good = ((p["contact_step"] < n) & (p["contact_foot"] >= 0) & p["contact_top"] &
                (p["contact_dist_m"] <= 0) & (force > 0))
        tread = list(p["geom_names"]).index("iic_tread_1")
        rows = np.where(good & (geom == tread))[0]
        first = int(p["contact_step"][rows].min()) if rows.size else None
        tick = int(p["inference_id"][n])
        assert tick == rejected["inference_id"] == obs["inference_id"][tick] == cmd["inference_id"][tick]
        result = []
        for v in rejected["violations"]:
            j = v["index"]
            assert cmd["joint_names"][j] == p["joint_names"][j] == v["joint"]
            assert v["value"] == p[v["field"]][n,j]
            result.append(dict(cohort=cohort,run_id=folder.name,seed=meta["seed"],
                               first_tread_contact_s=p["time_pre_s"][first] if first is not None else None,
                               rejected_s=p["time_post_s"][n],policy_s=obs["time_s"][tick],
                               depth_frame_ids=" ".join(map(str,obs["frame_id"][tick])),
                               joint=v["joint"],field=v["field"],lower=v["lower"],upper=v["upper"],
                               sampled_action=obs["action"][tick,j],raw_mapped_rad=cmd["mapped_target_rad"][tick,j],
                               applied_target_rad=cmd["applied_target_rad"][tick,j],
                               last_safe_q_rad=p["q_pre_rad"][n,j],last_safe_dq_rad_s=p["dq_pre_rad_s"][n,j],
                               requested_torque_nm=p["torque_requested_nm"][n,j],applied_torque_nm=p["torque_applied_nm"][n,j],
                               rejected_value=v["value"]))
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("additional",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=[]
    run_ids=set()
    for stage,root,n in (("nominal",args.base/"down",90),
                         ("expanded",args.base/"down60",10),("expanded",args.additional/"expanded",230)):
        dirs=sorted(x.parent for x in root.glob("*/manifest.json"))
        if len(dirs)!=n:
            raise ValueError(f"Expected {n} in {root}, got {len(dirs)}")
        for folder in dirs:
            if folder.name in run_ids:
                raise ValueError(f"Duplicate {folder.name}")
            run_ids.add(folder.name)
            rows.extend(inspect(folder,stage))
    with args.output.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
