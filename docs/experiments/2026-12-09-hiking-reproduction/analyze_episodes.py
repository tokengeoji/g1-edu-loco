# Author: Codex (IIC)
"""Extract the joined event for every trial and plot one example per termination joint and quantity."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def visibility(ids, names):
    """Use render hit identity only to evaluate adjacent returns from distinct course surfaces."""
    terrain = np.array([s == "iic_floor" or s == "iic_landing" or s.startswith("iic_tread_") for s in names])
    steps = np.array([s.startswith("iic_tread_") for s in names])
    known = (ids >= 0) & terrain[ids.clip(0)]
    stair_pixels = ((ids >= 0) & steps[ids.clip(0)]).sum(axis=(1, 2))
    edge = np.zeros(len(ids), dtype=int)
    for axis in (1, 2):
        first = np.take(ids, range(ids.shape[axis]-1), axis=axis)
        second = np.take(ids, range(1,ids.shape[axis]), axis=axis)
        both = np.take(known, range(ids.shape[axis]-1), axis=axis) & np.take(known, range(1,ids.shape[axis]), axis=axis)
        edge += ((first != second) & both).sum(axis=(1,2))
    return stair_pixels, edge


def first_above(t, a):
    ix = np.flatnonzero(a)
    return float(t[ix[0]]) if len(ix) else None


def analyze(folder):
    result = read_json(folder/"result.json")
    reject = read_json(folder/"rejected_step.json") if (folder/"rejected_step.json").exists() else {}
    with np.load(folder/"physics_steps.npz") as f, np.load(folder/"policy_steps.npz") as p, \
            np.load(folder/"commands.npz") as c, np.load(folder/"depth_frames.npz") as d:
        crop = d["visible_geom_id"][:,18:,16:-16]
        pixels, edge = visibility(crop, f["geom_names"])
        frames = p["frame_id"][-1]
        fid = frames[-1]
        age = p["frame_age_s"]
        raw = d["raw_axial_m"]
        near = raw[:,18:,16:-16]
        exposure = d["exposure_s"]
        geom = f["contact_terrain_geom"]
        hit_tread = np.array([name.startswith("iic_tread_") for name in f["geom_names"]])[geom.clip(0)] & (geom>=0)
        force = f["contact_wrench_local"][:,0]
        contact_steps = f["contact_step"]
        positive = (force > 0) & (f["contact_dist_m"] <= 0)
        valid = f["accepted"][contact_steps]
        side_hits = np.flatnonzero(hit_tread & positive & valid & ~f["contact_top"])
        top_hits = np.flatnonzero(hit_tread & positive & valid & f["contact_top"])
        t0 = f["time_pre_s"]
        ranges = dict(raw_valid_fraction=float(np.isfinite(raw).mean()),
                      crop_invalid_fraction=float((~np.isfinite(near)).mean()),
                      crop_invalid_final=float((~np.isfinite(near[fid])).mean()),
                      crop_valid_at_encoder_cap_fraction=float((near >= 2.5).mean()),
                      stair_pixels_final=int(pixels[fid]), adjacent_terrain_transitions_final=int(edge[fid]),
                      first_visible_tread_s=first_above(exposure,pixels>0), first_adjacent_transition_s=first_above(exposure,edge>0),
                      max_latest_frame_age_s=float(age[:,-1].max()), max_oldest_frame_age_s=float(age[:,0].max()),
                      first_loaded_riser_side_s=float(t0[contact_steps[side_hits[0]]]) if len(side_hits) else None,
                      first_loaded_tread_top_s=float(t0[contact_steps[top_hits[0]]]) if len(top_hits) else None)
        rows = []
        for v in reject.get("violations", [{}]):
            j = int(v.get("index", 23))
            obs = p["raw_body"][-1]
            q0, dq0 = f["q_pre_rad"][-1,j], f["dq_pre_rad_s"][-1,j]
            q1, dq1 = f["q_post_rad"][-1,j], f["dq_post_rad_s"][-1,j]
            t = p["time_s"]
            rows.append(dict(run_id=folder.name, outcome=result["outcome"], event_type=v.get("field","landing"),
                joint=str(c["joint_names"][j]), accepted=bool(f["accepted"][-1]),
                physics_step=int(f["physics_step"][-1]), inference_id=int(p["inference_id"][-1]),
                inference_s=float(t[-1]), exposure_frame_ids=" ".join(map(str,frames)),
                latest_exposure_s=float(exposure[fid]), candidate_s=float(f["time_post_s"][-1]),
                last_accepted_s=float(result["sim_time_s"]), crop_invalid_fraction=ranges["crop_invalid_final"],
                stair_crop_pixels=int(pixels[fid]), adjacent_terrain_transitions=int(edge[fid]),
                body_angular_xyz_rad_s=" ".join(map(str,obs[:3])), joint_observed_q_rel_rad=obs[9+j],
                joint_observed_dq_rad_s=obs[38+j], previous_action=p["previous_action"][-1,j],
                embedding_norm=float(np.linalg.norm(p["embedding"][-1])), raw_action=p["action"][-1,j],
                target_raw_mapped_rad=c["mapped_target_rad"][-1,j], target_applied_rad=c["applied_target_rad"][-1,j],
                tau_requested_nm=f["torque_requested_nm"][-1,j], tau_applied_nm=f["torque_applied_nm"][-1,j],
                q_pre_rad=q0, q_candidate_rad=q1, dq_pre_rad_s=dq0, dq_candidate_rad_s=dq1,
                bound_lower=v.get("lower"), bound_upper=v.get("upper"), candidate_excess=v.get("excess"),
                left_foot_clearance_m=f["foot_clearance_m"][-1,0], right_foot_clearance_m=f["foot_clearance_m"][-1,1],
                left_contact=bool(f["foot_contact"][-1,0]),right_contact=bool(f["foot_contact"][-1,1]),
                first_same_axis_command_clip_s=first_above(t,c["position_clip_mask"][:,j]|c["rate_clip_mask"][:,j]),
                first_loaded_riser_side_s=ranges["first_loaded_riser_side_s"],
                first_loaded_tread_top_s=ranges["first_loaded_tread_top_s"]))
        return rows, dict(run_id=folder.name, outcome=result["outcome"], **ranges)


def plot(folder, item, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    with np.load(folder/"physics_steps.npz") as f, np.load(folder/"policy_steps.npz") as p, \
            np.load(folder/"commands.npz") as c, np.load(folder/"depth_frames.npz") as d:
        j = list(c["joint_names"]).index(item["joint"])
        t, tf = p["time_s"], f["time_post_s"]
        section = t >= max(0,tf[-1]-.9)
        physics = tf >= max(0,tf[-1]-.9)
        frames = p["frame_id"][-1]
        fig = plt.figure(figsize=(9,9),constrained_layout=True)
        grid = GridSpec(6,4,figure=fig,height_ratios=(1.7,1,1,1.45,1.45,1.45))
        processed = p["encoder_input"][-1]
        latest = d["raw_axial_m"][frames[-1]]
        ax = fig.add_subplot(grid[0,:2])
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("lightgray")
        im = ax.imshow(latest, vmin=.30, vmax=3., cmap=cmap, interpolation="nearest")
        ax.set_title("Latest exposure, raw axial depth (m)", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=.7)
        ax.set_axis_off()
        ax = fig.add_subplot(grid[0,2:])
        ax.imshow(~np.isfinite(latest), vmin=0, vmax=1, cmap="gray", interpolation="nearest")
        ax.set_title("Stereo returns missing (white)", fontsize=8)
        ax.set_axis_off()
        for i in range(8):
            ax = fig.add_subplot(grid[1+i//4,i%4])
            ax.imshow(processed[i], vmin=0, vmax=1, cmap="gray", interpolation="nearest")
            ax.set_title(f"#{frames[i]}   {d['exposure_s'][frames[i]]:.3f} s", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{folder.name}    |    {item['joint']}    |    {item['event_type']}",fontsize=12)
        def panel(cell, series):
            ax = fig.add_subplot(cell)
            for x,y,label in series: ax.plot(x,y,lw=1,label=label)
            ax.axvline(tf[-1],color="black",lw=.8,ls=":")
            ax.grid(alpha=.22)
            ax.legend(fontsize=7,loc="best")
            ax.tick_params(labelsize=7)
            ax.set_xlim(max(0, tf[-1] - .9), tf[-1] + .01)
            return ax
        a,b=t[section],tf[physics]
        panel(grid[3,:2],[(a,np.linalg.norm(p["embedding"][section],axis=1),"embedding L2"),
                          (a,np.linalg.norm(p["normalized_body"][section],axis=1),"body (scaled) L2")])
        panel(grid[3,2:],[(a,p["action"][section,j],"raw action"),(a,p["previous_action"][section,j],"previous action")])
        angle_ax = panel(grid[4,:2],[(a,c["mapped_target_rad"][section,j],"raw target (rad)"),
              (a,c["applied_target_rad"][section,j],"limited target"),(b,f["q_post_rad"][physics,j],"joint angle (rad)")])
        if item["event_type"] == "q_post_rad":
            bound = item["bound_lower"] if item["q_candidate_rad"] < item["bound_lower"] else item["bound_upper"]
            angle_ax.axhline(bound, ls="--", lw=.8, color="red")
        panel(grid[4,2:],[(b,f["torque_requested_nm"][physics,j],"PD request (Nm)"),
                          (b,f["torque_applied_nm"][physics,j],"applied (Nm)")])
        ax=panel(grid[5,:2],[(b,f["dq_post_rad_s"][physics,j],"joint velocity (rad/s)")])
        if item["event_type"]=="dq_post_rad_s": ax.axhline(np.sign(item["dq_candidate_rad_s"])*c["max_dq_rad_s"][j],ls="--",lw=.8,color="red")
        ax.set_xlabel("simulation time (s)",fontsize=8)
        ax=panel(grid[5,2:],[(b,f["foot_clearance_m"][physics,0],"L clearance (m)"),(b,f["foot_clearance_m"][physics,1],"R clearance (m)")])
        for side,col in enumerate(("tab:blue","tab:orange")):
            mask=f["foot_contact"][physics,side]
            ax.scatter(b[mask],np.full(mask.sum(),-.06-.012*side),s=1,c=col)
        ax.set_xlabel("simulation time (s); dots = foot contact",fontsize=8)
        fig.savefig(output,dpi=105)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=[]
    sensors=[]
    paths={}
    for folder in sorted(p.parent for p in args.root.glob("M*/M*/result.json")):
        events,visibility_row=analyze(folder)
        rows.extend(events)
        sensors.append(visibility_row)
        paths[folder.name]=folder
    write_csv(args.output/"terminal-events.csv",rows)
    write_csv(args.output/"depth-visibility.csv",sensors)
    figures=args.output/"figures"
    figures.mkdir(exist_ok=True)
    groups={}
    for row in rows:
        key=(row["event_type"],row["joint"],row["outcome"])
        groups.setdefault(key,row)
    for row in rows:
        if row["run_id"] in ("M0-stairs15-v050-r1", "M0-stairs075-v050-r1", "M0-stairs05-v050-r1"):
            groups[(row["event_type"], row["joint"], row["outcome"])] = row
    gallery=[]
    for (kind,joint,outcome),row in groups.items():
        path=figures/f"{outcome}-{kind}-{joint}.png"
        plot(paths[row["run_id"]],row,path)
        gallery.append(f'- {row["run_id"]}, {joint}, {kind}. [시간 그래프](figures/{path.name})')
    (args.output/"figures.md").write_text("<!-- Author: Codex (IIC) -->\n# 종료 순간의 입력과 물리 반응\n\n"
        "첫 줄은 실제 정책이 소비한 SIM 광축 깊이와 결측 마스크이고 다음 8장은 마지막 인코더가 사용한 전처리 영상이다. 아래 그래프는 마지막 0.9초의 신체 관측·깊이 특징, 행동, 관절 목표·실제각, 토크, 각속도 및 양발 여유 높이를 같은 SIM 시각으로 표시한다. "
        "검은 세로선은 마지막 후보 시각이다. 거부 후보는 마지막 점 하나다. 상단 도달에서는 왼쪽 무릎을 예시로 선택했다.\n\n"+"\n".join(gallery)+"\n")


if __name__=="__main__":
    main()
