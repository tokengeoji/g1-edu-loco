#!/usr/bin/env python3
"""Interactive, DDS-free G1 policy teleoperation and recording in MuJoCo."""
import argparse, csv, json, os, shutil, threading, time
from datetime import datetime, timezone
from pathlib import Path
import yaml
import numpy as np
import mujoco
import mujoco.viewer
import imageio.v2 as imageio
import torch

from plot_summary import make_summary
from run_experiment import (JOINTS, POLICY, RL, body_name, classify_contact,
                            make_scene, mju_quat_to_euler, quat_gravity)

ROOT=Path(__file__).resolve().parent
FIELDS=["sim_time_s","video_time_s","key_event_time_s","teleop_key","cmd_vx_mps","cmd_vy_mps","cmd_yaw_rps","actual_forward_speed_mps","actual_lateral_speed_mps","actual_world_vx_mps","actual_world_vy_mps","pelvis_x_m","pelvis_y_m","pelvis_z_m","pelvis_roll_rad","pelvis_pitch_rad","pelvis_yaw_rad","pelvis_omega_x_rps","pelvis_omega_y_rps","pelvis_omega_z_rps"]
for n in JOINTS: FIELDS += [f"{n}_target_rad",f"{n}_actual_rad",f"{n}_velocity_rad_s"]
FIELDS += ["contact_foot","contact_surface","contact_type","contact_x_m","contact_y_m","contact_z_m"]

def key_char(key):
    if key in (32,): return "z"  # z is explicit zero; Space remains MuJoCo's pause key.
    if key in (256,): return "escape"
    if key in (257, 335): return "enter"
    if key in (262,): return "right"
    if key in (263,): return "left"
    if key in (264,): return "down"
    if key in (265,): return "up"
    try: return chr(key).lower()
    except (TypeError, ValueError): return ""

class ManualRun:
    def __init__(self, mode, cfg, scene, model, data, renderer):
        self.mode,self.cfg,self.scene,self.m,self.d,self.renderer=mode,cfg,scene,model,data,renderer
        self.lock=threading.Lock(); self.actions=[]; self.quit=False; self.paused=False
        self.cmd=np.array(cfg["experiment"].get("manual_initial_command",[0.0,0.0,0.0]),dtype=np.float32); self.speed_scale=1.0; self.target=np.array(cfg["policy"]["default_angles"],np.float32)
        self.record=None; self.run_number=0; self.last_contact_signature=None; self.contact_events=[]
        self.pending_log_event=None
        self.policy=torch.jit.load(str(POLICY),map_location="cpu"); self.policy.eval()
        self.obs=np.zeros(47,np.float32); self.action=np.zeros(12,np.float32)
        self.joint_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINTS])
        self.qadr=np.array([model.jnt_qposadr[j] for j in self.joint_ids]); self.vadr=np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        self.kp=np.array(cfg["policy"]["kps"],np.float32); self.kd=np.array(cfg["policy"]["kds"],np.float32); self.default=self.target.copy()
        self.initial_qpos=data.qpos.copy(); self.initial_qvel=data.qvel.copy(); self.pelvis_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"pelvis")
        self.csv_fields=FIELDS

    def enqueue(self, key):
        with self.lock: self.actions.append((key,time.monotonic()))

    def status(self, text):
        print(f"[MuJoCo] {text} | command=({self.cmd[0]:+.2f},{self.cmd[1]:+.2f},{self.cmd[2]:+.2f}) | recording={'ON' if self.record else 'OFF'} | paused={'YES' if self.paused else 'NO'}",flush=True)

    def handle_actions(self):
        with self.lock:
            actions,self.actions=self.actions,[]
        for key,_wall in actions:
            if key in ("w","s","a","d","q","e","up","down","left","right","z"):
                self.pending_log_event=(key,float(self.d.time))
            if key in ("escape",):
                self.status("mode selection is not used; no change"); continue
            if key in ("x",): self.quit=True; continue
            if key in ("u",): self.paused=not self.paused; self.status("pause toggled"); continue
            if key in ("t",): self.reset(); continue
            if key in ("i",): self.start_record(); continue
            if key in ("o",): self.stop_record("operator_stop"); continue
            if key in ("z",): self.cmd[:]=0; self.status("command set to zero"); continue
            if key in ("+", "="): self.speed_scale=min(2.0,self.speed_scale+0.25); self.status("speed scale increased"); continue
            if key in ("-",): self.speed_scale=max(0.5,self.speed_scale-0.25); self.status("speed scale decreased"); continue
            mapping={"w":(0.15,0,0),"s":(-0.15,0,0),"a":(0,0.10,0),"d":(0,-0.10,0),"q":(0,0,0.30),"e":(0,0,-0.30),"up":(0.15,0,0),"down":(-0.15,0,0),"left":(0,0,0.30),"right":(0,0,-0.30)}
            if key in mapping:
                self.cmd[:]=np.array(mapping[key],np.float32)*self.speed_scale; self.status(f"teleop {key}")

    def reset(self):
        if self.record: self.stop_record("reset")
        self.d.qpos[:]=self.initial_qpos; self.d.qvel[:]=self.initial_qvel; self.d.time=0.0; self.cmd[:]=0; self.target[:]=self.default; self.action[:]=0; self.obs[:]=0; self.last_contact_signature=None; self.contact_events=[]
        mujoco.mj_forward(self.m,self.d); self.status("reset to initial position; previous record preserved")

    def next_run_dir(self):
        root=ROOT/"runs"; root.mkdir(exist_ok=True)
        existing=[int(p.name.split("_")[1]) for p in root.glob("manual_*_*") if p.name.split("_")[1].isdigit()]
        n=max(existing,default=0)+1
        return n,root/f"manual_{n:04d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    def start_record(self):
        if self.record: self.status("recording already active"); return
        n,out=self.next_run_dir(); out.mkdir(parents=True); self.run_number=n
        shutil.copy(ROOT/"config.yaml",out/"config.yaml"); shutil.copy(self.scene,out/"scene.xml"); shutil.copy(self.scene.parent/"g1_12dof.xml",out/"g1_12dof.xml")
        self.last_contact_signature=None; self.contact_events=[]
        self.record={"out":out,"start_time":float(self.d.time),"csv":open(out/"signals.csv","w",newline=""),"writer":imageio.get_writer(out/"side_view.mp4",fps=self.cfg["experiment"]["video_fps"],codec="libx264",quality=7),"wr":None,"last_event":None}
        self.record["wr"]=csv.DictWriter(self.record["csv"],fieldnames=self.csv_fields); self.record["wr"].writeheader(); self.status(f"recording started: {out}")
        # Make an immediate start-then-reset a valid, graphable attempt.
        self.policy_step(); self.log_row(None,None); self.renderer.update_scene(self.d,self.camera); self.record["writer"].append_data(self.renderer.render())

    def stop_record(self, reason):
        if not self.record: return
        rec=self.record; self.record=None
        rec["writer"].close(); rec["csv"].close()
        quat_e=mju_quat_to_euler(self.d.qpos[3:7])
        summary={"mode":self.mode,"recording_stop_reason":reason,"video_start_sim_time_s":rec["start_time"],"model":"official g1_12dof.xml via scene.xml","policy":"official deploy/pre_train/g1/motion.pt","units":"SI; world x forward/y left/z up; angles rad; angular rates rad/s","commands_start_at_zero":True,"contact_events":self.contact_events,"classification":{"top_contact_is_not_climbing_success":True,"outcome":"contact not observed" if not self.contact_events else "contact events recorded; inspect sustained post-contact stability"},"final_pelvis":{"x_m":float(self.d.qpos[0]),"z_m":float(self.d.qpos[2]),"roll_rad":float(quat_e[0]),"pitch_rad":float(quat_e[1])},"data_provenance":{"simulator_exact":"qpos/qvel, MuJoCo contacts, command and policy targets","real_robot_candidates":"IMU, joint encoders, command, side video and foot contact/force","real_target_angle_availability":"needs confirmation in the physical control mode"}}
        (rec["out"]/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
        make_summary(rec["out"]); self.status(f"recording saved: {rec['out']}")

    def policy_step(self):
        p=self.cfg["policy"]; q=self.d.qpos[self.qadr].copy(); dq=self.d.qvel[self.vadr].copy(); quat=self.d.qpos[3:7]; omega=self.d.qvel[3:6]
        self.obs[:3]=omega*p["ang_vel_scale"]; self.obs[3:6]=quat_gravity(quat); self.obs[6:9]=self.cmd*np.array(p["cmd_scale"]); self.obs[9:21]=(q-self.default)*p["dof_pos_scale"]; self.obs[21:33]=dq*p["dof_vel_scale"]; self.obs[33:45]=self.action
        phase=(self.d.time%0.8)/0.8; self.obs[45:47]=[np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)]
        self.action=self.policy(torch.from_numpy(self.obs).unsqueeze(0)).detach().numpy().squeeze(); self.target=self.action*p["action_scale"]+self.default

    def log_row(self, key_event, event_time):
        if not self.record: return
        q=self.d.qpos[self.qadr].copy(); dq=self.d.qvel[self.vadr].copy(); quat=self.d.qpos[3:7]; omega=self.d.qvel[3:6]
        R=self.d.xmat[self.pelvis_id].reshape(3,3); world_v=self.d.qvel[0:3].copy(); local_v=R.T@world_v; euler=mju_quat_to_euler(quat); rec=self.record
        row={"sim_time_s":f"{self.d.time:.6f}","video_time_s":f"{self.d.time-rec['start_time']:.6f}","key_event_time_s":"" if event_time is None else f"{event_time:.6f}","teleop_key":key_event or "","cmd_vx_mps":self.cmd[0],"cmd_vy_mps":self.cmd[1],"cmd_yaw_rps":self.cmd[2],"actual_forward_speed_mps":local_v[0],"actual_lateral_speed_mps":local_v[1],"actual_world_vx_mps":world_v[0],"actual_world_vy_mps":world_v[1],"pelvis_x_m":self.d.qpos[0],"pelvis_y_m":self.d.qpos[1],"pelvis_z_m":self.d.qpos[2],"pelvis_roll_rad":euler[0],"pelvis_pitch_rad":euler[1],"pelvis_yaw_rad":euler[2],"pelvis_omega_x_rps":omega[0],"pelvis_omega_y_rps":omega[1],"pelvis_omega_z_rps":omega[2]}
        for i,n in enumerate(JOINTS): row.update({f"{n}_target_rad":self.target[i],f"{n}_actual_rad":q[i],f"{n}_velocity_rad_s":dq[i]})
        cfoot=csurf=ctype=""; cpos=["","",""]
        for ci in range(self.d.ncon):
            c=self.d.contact[ci]; hit=classify_contact(self.m,c.geom1,c.geom2,c)
            if hit: cfoot,csurf,ctype=hit; cpos=[f"{x:.6f}" for x in c.pos]; break
        row.update({"contact_foot":cfoot,"contact_surface":csurf,"contact_type":ctype,"contact_x_m":cpos[0],"contact_y_m":cpos[1],"contact_z_m":cpos[2]}); rec["wr"].writerow(row)
        if ctype:
            sig=(cfoot,csurf,ctype)
            if sig!=self.last_contact_signature:
                event={"time_s":float(self.d.time),"video_time_s":float(self.d.time-rec["start_time"]),"foot":cfoot,"surface":csurf,"type":ctype,"point_m":[float(x) for x in c.pos]}; self.contact_events.append(event); self.last_contact_signature=sig

    def frame(self):
        if self.record: self.renderer.update_scene(self.d,self.camera); self.record["writer"].append_data(self.renderer.render())

    def run(self, viewer, duration=None):
        dt=self.cfg["experiment"]["dt_s"]; dec=self.cfg["experiment"]["control_decimation"]; frame_every=max(1,int(1/(dt*self.cfg["experiment"]["video_fps"]))); start=time.monotonic(); step=0; pending_key=None; pending_time=None
        self.status("ready; command starts at zero")
        while viewer.is_running() and not self.quit and (duration is None or self.d.time<duration):
            self.handle_actions()
            if self.paused: viewer.sync(); time.sleep(0.02); continue
            tau=(self.target-self.d.qpos[self.qadr])*self.kp-self.kd*self.d.qvel[self.vadr]; self.d.ctrl[:]=tau; mujoco.mj_step(self.m,self.d); step+=1
            if step%dec==0:
                self.policy_step(); event=self.pending_log_event; self.pending_log_event=None; pending_key=event[0] if event else None; pending_time=event[1] if event else None; self.log_row(pending_key,pending_time)
            if step%frame_every==0 and self.record: self.renderer.update_scene(self.d,self.camera); self.record["writer"].append_data(self.renderer.render())
            viewer.sync(); elapsed=time.monotonic()-start; wait=(step*dt)-elapsed
            if wait>0: time.sleep(min(wait,0.02))
        if self.record: self.stop_record("normal_exit")

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--scene",choices=("flat","stairs")); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--duration",type=float); args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text()); mode=args.scene
    if mode is None:
        print("MuJoCo 장면 선택: 1=평지, 2=19 cm 계단 한 칸",flush=True); mode={"1":"flat","2":"stairs"}.get(input("선택: ").strip())
    if mode not in ("flat","stairs"): raise SystemExit("평지/계단 선택이 필요합니다.")
    scene_dir=ROOT/"runs"/"_manual_scenes"; scene_dir.mkdir(parents=True,exist_ok=True); scene=scene_dir/f"scene_{mode}.xml"; make_scene(scene,mode,cfg)
    m=mujoco.MjModel.from_xml_path(str(scene)); d=mujoco.MjData(m); m.opt.timestep=cfg["experiment"]["dt_s"]; renderer=mujoco.Renderer(m,height=cfg["experiment"]["video_height"],width=cfg["experiment"]["video_width"]); cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE; cam.lookat[:]=[1.0,0,0.75]; cam.distance=3.2; cam.azimuth=180; cam.elevation=-12
    sim=ManualRun(mode,cfg,scene,m,d,renderer); sim.camera=cam
    def callback(key): sim.enqueue(key_char(key))
    print("키 입력 창: MuJoCo viewer | w/s 전후, a/d 좌우, q/e 회전 | z 명령0 | +/- 배율 | u 일시정지/재개 | t 리셋 | i 기록 시작 | o 기록 종료 | x 종료",flush=True)
    try:
        with mujoco.viewer.launch_passive(m,d,key_callback=callback) as viewer: sim.run(viewer,args.duration)
    finally:
        if sim.record: sim.stop_record("normal_exit"); renderer.close()

if __name__=="__main__": main()
