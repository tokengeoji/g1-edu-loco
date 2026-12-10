# Author: Codex (IIC)
"""Link fixed-seed whole-course and isolated one-direction measurements."""
import argparse
import csv
import importlib.util
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    rows=list(csv.DictReader((HERE/"trials.csv").open()))
    matched={direction:{} for direction in ("up","down")}
    source={"up":("stair-optics-scalar-1210/up",),"down":("stair-optics-scalar-1210/down","stair-optics-ext-1210/expanded")}
    for direction, stages in source.items():
        for stage in stages:
            for rec in json.loads((args.runs/stage/"stage-results.json").read_text())["records"]:
                if (rec["steps"],rec["approach"],rec["speed"],rec["knee"],rec["delay"])!=(4,.85,.5,0.,0):
                    continue
                key=(rec["seed"],rec["y"],rec["height"],rec["going"])
                if key in matched[direction]:
                    raise ValueError((direction,key))
                matched[direction][key]=(stage+"/"+rec["run_id"],rec["outcome"])
    lead_path=HERE.parent/"2026-12-10-stair-rl-prep/lead-foot/analyze.py"
    spec=importlib.util.spec_from_file_location("stair_lead_foot",lead_path)
    lead=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lead)
    model=json.loads(lead.MODEL_FILE.read_text())
    linked=[]
    for row in rows:
        key=(int(row["seed"]),float(row["y_m"]),float(row["height_m"]),float(row["going_m"]))
        up=matched["up"].get(key,(None,None))
        down=matched["down"][key]
        start=lead.analyze(args.runs/"continuous-stairs-1210/episodes"/row["run_id"],"continuous",model)
        if start["tread_support_foot"]!=row["ascent_first_tread_foot"]:
            raise ValueError(f"First sustained tread contact disagreement: {row['run_id']}")
        linked.append(dict(start_lift_20ms_foot=start["lift_20ms_foot"],start_lift_20ms_s=start["lift_20ms_s"],
                      start_forward_50mm_foot=start["forward_50mm_foot"],start_forward_50mm_s=start["forward_50mm_s"],
                      run_id=row["run_id"],height_m=key[2],going_m=key[3],seed=key[0],y_m=key[1],
                      continuous_outcome=row["outcome"],continuous_upper_crossed_s=row["upper_crossed_s"],
                      standalone_up_path=up[0],standalone_up_arrival_outcome=up[1],
                      standalone_down_path=down[0],standalone_down_stopped_outcome=down[1]))
    with args.output.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=linked[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(linked)


if __name__=="__main__":
    main()
