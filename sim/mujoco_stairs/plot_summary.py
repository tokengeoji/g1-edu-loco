#!/usr/bin/env python3
"""Create the common three-panel summary plot from a signals.csv run."""
import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def f(row, key):
    value=row.get(key, "")
    return float(value) if value not in (None, "") else float("nan")

def make_summary(run_dir):
    run_dir=Path(run_dir); rows=list(csv.DictReader((run_dir/"signals.csv").open(newline="")))
    if not rows: raise ValueError(f"empty signals.csv: {run_dir}")
    t=[f(r,"sim_time_s") for r in rows]
    fig, axes=plt.subplots(3,1,figsize=(14,10),sharex=True,constrained_layout=True)
    ax=axes[0]
    ax.plot(t,[f(r,"cmd_vx_mps") for r in rows],label="command vx",linewidth=2)
    ax.plot(t,[f(r,"actual_forward_speed_mps") for r in rows],label="actual forward speed",linewidth=1.5)
    ax.set_ylabel("speed (m/s)"); ax.grid(alpha=.3); ax.legend(loc="upper right")
    ax=axes[1]
    for side,color in (("left","tab:blue"),("right","tab:orange")):
        for joint,style in (("knee","-"),("ankle_pitch","--")):
            ax.plot(t,[f(r,f"{side}_{joint}_joint_target_rad") for r in rows],color=color,linestyle=style,label=f"{side} {joint} target")
            ax.plot(t,[f(r,f"{side}_{joint}_joint_actual_rad") for r in rows],color=color,linestyle=":",alpha=.9,label=f"{side} {joint} actual")
    ax.set_ylabel("joint angle (rad)"); ax.grid(alpha=.3); ax.legend(ncol=2,fontsize=8,loc="upper right")
    ax=axes[2]
    ax.plot(t,[f(r,"pelvis_pitch_rad") for r in rows],label="torso pitch")
    ax.plot(t,[f(r,"pelvis_roll_rad") for r in rows],label="torso roll")
    ax.set_ylabel("angle (rad)"); ax.set_xlabel("simulation time (s)"); ax.grid(alpha=.3); ax.legend(loc="upper right")
    events=[]
    summary_path=run_dir/"summary.json"
    if summary_path.exists():
        summary=json.loads(summary_path.read_text())
        for event in summary.get("contact_events", []):
            if event.get("type") in ("stair_front_face","stair_top","stair_edge_or_unclear","판별 불가"):
                ts=float(event["time_s"]); events.append(event)
                for axis in axes: axis.axvline(ts,color="crimson",alpha=.35)
                axes[0].annotate(f'{event.get("foot","?")} {event.get("type")}\nvideo {event.get("video_time_s",ts):.3f}s',xy=(ts,0.98),xycoords=("data","axes fraction"),rotation=90,va="top",fontsize=7,color="crimson")
    fig.suptitle(f"G1-EDU MuJoCo run: {run_dir.name}\ncontact events: {len(events)}")
    fig.savefig(run_dir/"summary.png",dpi=150)
    plt.close(fig)
    return run_dir/"summary.png"

if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("run_dir"); args=parser.parse_args()
    print(make_summary(args.run_dir))
