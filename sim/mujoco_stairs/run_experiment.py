#!/usr/bin/env python3
"""Headless Unitree G1 official MuJoCo policy run with stair instrumentation."""
import argparse, csv, json, math, os, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import yaml
import numpy as np
import mujoco
import imageio.v2 as imageio
import torch
from plot_summary import make_summary

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[1]
RL = Path(os.environ.get("UNITREE_RL_GYM_ROOT", PROJECT_ROOT / "vendor/unitree_rl_gym"))
MUJOCO_REPO = Path(os.environ.get("UNITREE_MUJOCO_ROOT", PROJECT_ROOT / "vendor/unitree_mujoco"))
MODEL_SCENE = RL / "resources/robots/g1_description/scene.xml"
POLICY = RL / "deploy/pre_train/g1/motion.pt"
JOINTS = ["left_hip_pitch_joint","left_hip_roll_joint","left_hip_yaw_joint","left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint","right_hip_pitch_joint","right_hip_roll_joint","right_hip_yaw_joint","right_knee_joint","right_ankle_pitch_joint","right_ankle_roll_joint"]
FOOT_BODY_KEYS = ("left_ankle_roll", "right_ankle_roll")

def quat_gravity(q):
    qw,qx,qy,qz = q
    return np.array([2*(-qz*qx+qw*qy), -2*(qz*qy+qw*qx), 1-2*(qw*qw+qz*qz)])

def make_scene(path, mode, cfg):
    e=cfg["experiment"]; friction=e["friction"]
    stairs=""
    if mode == "stairs":
        for i in range(e["stair_count"]):
            x=e["first_riser_x_m"] + (i+0.5)*e["stair_depth_m"]
            h=(i+1)*e["stair_rise_m"]
            stairs += f'<geom name="step_{i+1}_top" type="box" pos="{x:.6f} 0 {h/2:.6f}" size="{e["stair_depth_m"]/2:.6f} {e["stair_width_m"]/2:.6f} {h/2:.6f}" friction="{friction} {friction} {friction}" rgba="0.65 0.42 0.20 1"/>'
    # Expand the official scene text so its relative mesh/include paths remain valid.
    model_copy=path.parent/"g1_12dof.xml"
    model_xml=(RL/"resources/robots/g1_description/g1_12dof.xml").read_text(encoding='utf-8').replace('meshdir="meshes/"', f'meshdir="{RL / "resources/robots/g1_description/meshes"}/"')
    model_copy.write_text(model_xml, encoding='utf-8')
    xml=MODEL_SCENE.read_text(encoding='utf-8').replace('file="g1_12dof.xml"', 'file="g1_12dof.xml"').replace('<global azimuth="-140" elevation="-20"/>', f'<global azimuth="-140" elevation="-20" offwidth="{e["video_width"]}" offheight="{e["video_height"]}"/>').replace('</worldbody>', stairs+'</worldbody>')
    xml=xml.replace('model="g1 scene"', f'model="g1_edu_{mode}"')
    path.write_text(xml, encoding='utf-8')

def body_name(m, body_id):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(body_id)) or ""

def classify_contact(m, g1, g2, contact):
    names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g1)) or "", mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g2)) or ""]
    foot=None
    for g in (g1,g2):
        b=body_name(m,m.geom_bodyid[int(g)])
        if "left_ankle_roll" in b: foot="left"
        if "right_ankle_roll" in b: foot="right"
    step=next((n for n in names if n.startswith("step_")), None)
    if foot and step:
        nz=abs(float(contact.frame[2]))
        kind="stair_top" if nz > 0.75 else ("stair_front_face" if abs(float(contact.frame[0])) > 0.75 else "stair_edge_or_unclear")
        return foot, step, kind
    return None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["flat","stairs"],required=True); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--duration",type=float); args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text()); e=cfg["experiment"]
    if args.duration: e["duration_s"]=args.duration
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+f"_{args.mode}"
    out=ROOT/"runs"/run_id; out.mkdir(parents=True)
    shutil.copy(args.config,out/"config.yaml")
    scene=out/"scene.xml"; make_scene(scene,args.mode,cfg)
    m=mujoco.MjModel.from_xml_path(str(scene)); d=mujoco.MjData(m); m.opt.timestep=e["dt_s"]
    policy=torch.jit.load(str(POLICY),map_location="cpu"); policy.eval()
    p=cfg["policy"]; default=np.array(p["default_angles"],np.float32); kp=np.array(p["kps"],np.float32); kd=np.array(p["kds"],np.float32)
    joint_ids=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINTS]); qadr=np.array([m.jnt_qposadr[j] for j in joint_ids]); vadr=np.array([m.jnt_dofadr[j] for j in joint_ids])
    assert np.all(joint_ids>=0), [JOINTS[i] for i,x in enumerate(joint_ids) if x<0]
    # Official initial pose: model's free joint qpos starts at body XML z=0.793.
    d.qpos[7:7+12]=default; mujoco.mj_forward(m,d)
    renderer=mujoco.Renderer(m,height=e["video_height"],width=e["video_width"]); cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE; cam.lookat[:]=[1.0,0,0.75]; cam.distance=3.2; cam.azimuth=180; cam.elevation=-12
    video=imageio.get_writer(out/"side_view.mp4",fps=e["video_fps"],codec="libx264",quality=7)
    fields=["sim_time_s","video_time_s","key_event_time_s","teleop_key","cmd_vx_mps","cmd_vy_mps","cmd_yaw_rps","actual_forward_speed_mps","actual_lateral_speed_mps","actual_world_vx_mps","actual_world_vy_mps","pelvis_x_m","pelvis_y_m","pelvis_z_m","pelvis_roll_rad","pelvis_pitch_rad","pelvis_yaw_rad","pelvis_omega_x_rps","pelvis_omega_y_rps","pelvis_omega_z_rps"]
    for n in JOINTS: fields += [f"{n}_target_rad",f"{n}_actual_rad",f"{n}_velocity_rad_s"]
    fields += ["contact_foot","contact_surface","contact_type","contact_x_m","contact_y_m","contact_z_m"]
    csvf=open(out/"signals.csv","w",newline=""); wr=csv.DictWriter(csvf,fieldnames=fields); wr.writeheader()
    action=np.zeros(12,np.float32); target=default.copy(); obs=np.zeros(47,np.float32); contacts=[]; first_contact=None; frame_every=max(1,int(1/(e["dt_s"]*e["video_fps"])))
    for step in range(int(e["duration_s"]/e["dt_s"])):
        tau=(target-d.qpos[qadr])*kp-kd*d.qvel[vadr]; d.ctrl[:]=tau; mujoco.mj_step(m,d)
        if step % e["control_decimation"] == 0:
            q=d.qpos[qadr].copy(); dq=d.qvel[vadr].copy(); quat=d.qpos[3:7]; omega=d.qvel[3:6]
            obs[:3]=omega*p["ang_vel_scale"]; obs[3:6]=quat_gravity(quat); cmd=np.array([e["command_vx_mps"],e["command_vy_mps"],e["command_yaw_rps"]],np.float32); obs[6:9]=cmd*np.array(p["cmd_scale"]); obs[9:21]=(q-default)*p["dof_pos_scale"]; obs[21:33]=dq*p["dof_vel_scale"]; obs[33:45]=action; phase=(step*e["dt_s"]%0.8)/0.8; obs[45:47]=[math.sin(2*math.pi*phase),math.cos(2*math.pi*phase)]
            action=policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze(); target=action*p["action_scale"]+default
            cfoot=csurf=ctype=""; cpos=["","",""]
            for ci in range(d.ncon):
                c=d.contact[ci]; hit=classify_contact(m,c.geom1,c.geom2,c)
                if hit:
                    cfoot,csurf,ctype=hit; cpos=list(map(lambda x:f"{x:.6f}",d.contact[ci].pos)); contacts.append({"time_s":d.time,"foot":cfoot,"surface":csurf,"type":ctype,"point_m":cpos})
                    if first_contact is None: first_contact=contacts[-1].copy()
                    break
            quat_e=mju_quat_to_euler(quat); R=d.xmat[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"pelvis")].reshape(3,3); world_v=d.qvel[0:3].copy(); local_v=R.T@world_v
            row={"sim_time_s":f"{d.time:.6f}","video_time_s":f"{d.time:.6f}","key_event_time_s":"","teleop_key":"","cmd_vx_mps":e["command_vx_mps"],"cmd_vy_mps":e["command_vy_mps"],"cmd_yaw_rps":e["command_yaw_rps"],"actual_forward_speed_mps":local_v[0],"actual_lateral_speed_mps":local_v[1],"actual_world_vx_mps":world_v[0],"actual_world_vy_mps":world_v[1],"pelvis_x_m":d.qpos[0],"pelvis_y_m":d.qpos[1],"pelvis_z_m":d.qpos[2],"pelvis_roll_rad":quat_e[0],"pelvis_pitch_rad":quat_e[1],"pelvis_yaw_rad":quat_e[2],"pelvis_omega_x_rps":omega[0],"pelvis_omega_y_rps":omega[1],"pelvis_omega_z_rps":omega[2],"contact_foot":cfoot,"contact_surface":csurf,"contact_type":ctype,"contact_x_m":cpos[0],"contact_y_m":cpos[1],"contact_z_m":cpos[2]}
            for i,n in enumerate(JOINTS): row.update({f"{n}_target_rad":target[i],f"{n}_actual_rad":q[i],f"{n}_velocity_rad_s":dq[i]})
            wr.writerow(row)
        if step % frame_every == 0:
            renderer.update_scene(d,cam); video.append_data(renderer.render())
    video.close(); csvf.close(); renderer.close()
    x=float(d.qpos[0]); z=float(d.qpos[2]); landed=any(c["type"]=="stair_top" for c in contacts); reached=(args.mode=="stairs" and x >= e["first_riser_x_m"]); front=any(c["type"]=="stair_front_face" for c in contacts); unclear=any(c["type"]=="stair_edge_or_unclear" for c in contacts)
    outcome="stair reached; front-face strike; no top landing" if front and not landed else ("stair top contact observed; climbing success not established" if landed else "stair not reached")
    event_contacts=[]; seen=set()
    for contact in contacts:
        signature=(contact["foot"],contact["surface"],contact["type"])
        if signature not in seen:
            event_contacts.append({**contact,"video_time_s":contact["time_s"]}); seen.add(signature)
    summary={"run_id":run_id,"mode":args.mode,"repository_commits":{"unitree_rl_gym":subprocess.check_output(["git","-C",str(RL),"rev-parse","HEAD"],text=True).strip(),"unitree_mujoco":subprocess.check_output(["git","-C",str(MUJOCO_REPO),"rev-parse","HEAD"],text=True).strip()},"model":"official g1_12dof.xml via scene.xml","policy":"official deploy/pre_train/g1/motion.pt","sim_time_s":float(d.time),"final_pelvis":{"x_m":x,"z_m":z},"stair_geometry_validation":{"rise_config_m":e["stair_rise_m"],"top_height_above_floor_m":e["stair_rise_m"] if args.mode=="stairs" else None,"verified":args.mode=="stairs" and abs(e["stair_rise_m"]-0.19)<1e-9},"first_stair_contact":first_contact,"contact_count":len(contacts),"contact_events":event_contacts,"classification":{"reached_stair":bool(reached),"front_face_contact_observed":front,"top_surface_contact_observed":bool(landed),"edge_or_unclear_contact_observed":unclear,"post_landing_balance_loss":bool((front or landed) and (z<0.55 or abs(quat_e[0])>0.8 or abs(quat_e[1])>0.8)),"outcome":outcome,"note":"A single top contact is not treated as climbing success; sustained forward progress and post-contact stability require separate analysis."},"data_provenance":{"simulator_exact":"qpos/qvel, MuJoCo contacts, commanded target angles","real_robot_candidates":"IMU orientation/angular velocity, joint encoder angles/velocities, commanded velocity, foot force/contact if available, side video","real_target_angle_availability":"needs confirmation in the physical control mode"},"units":"SI; angles rad; angular rates rad/s; world x forward/y left/z up"}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"); make_summary(out)
    print(json.dumps({"run":str(out),"csv":str(out/"signals.csv"),"video":str(out/"side_view.mp4"),"summary":str(out/"summary.json"),"final_x":x,"contacts":len(contacts)},ensure_ascii=False))

def mju_quat_to_euler(q):
    w,x,y,z=q; return np.array([math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),math.asin(np.clip(2*(w*y-z*x),-1,1)),math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))])
if __name__=="__main__": main()
