"""Screen a distant optical anchor on frozen trajectories using only depth, IMU and local ankle FK as estimator inputs."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import numpy as np

from simulation.isaaclab.stair_entry_readiness import StereoEntry, _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v2 import measured_depth_of_tread
from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_recovery_panel import digest
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_policy import load_config

# Set before observing held-position errors. The fit tests use only measured quantities.
SPEC=dict(far_range_m=[.60,1.0],blind_range_m=.50,consecutive_exposures=3,
          max_range_spread_m=.035,max_rise_spread_m=.018,max_width_spread_m=.035,max_yaw_spread_rad=.06,
          freeze_below_predicted_m=.60,max_identity_residual_m=.045,max_identity_height_m=.025,
          max_age_s=1.6,max_travel_m=.55,max_forward_uncertainty_m=.035,
          max_vertical_error_m=.019,max_horizontal_error_m=.035,max_heading_error_rad=.12,
          horizontal_model='10 mm plus half cluster spread plus 4% of horizontal travel plus 5 mm per second')


def finite(v):
    return float(v) if np.isfinite(v) else None


def yaw_of(q):
    w,x,y,z=q
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


class Anchor:
    def __init__(self):
        self.odom=np.zeros(3)
        self.yaw=0.
        self.previous=None
        self.window=deque(maxlen=3)
        self.anchor=None
        self.far_frames=0
        self.qualified_frames=0
        self.updates=0
        self.frozen=False
        self.identity_rejections=0

    def body(self,feet,gravity,angular,request):
        valid=(feet.shape==(2,7) and np.isfinite(feet).all() and np.isfinite(gravity).all()
               and -gravity[2]>=.90 and np.isfinite(angular).all() and np.linalg.norm(angular[:2])<1.7)
        if not valid:
            self.previous=None
            self.anchor=None
            self.window.clear()
            return
        self.yaw+=float(angular @ (-gravity))*.020
        basis=_level_basis(-gravity)
        toe=(feet[:,:3]+_rotate(feet[:,3:],np.array([.145,0.,-.028])))@basis
        heel=(feet[:,:3]+_rotate(feet[:,3:],np.array([-.050,0.,-.035])))@basis
        marks=np.stack((toe,heel),axis=1)
        cy,sy=np.cos(self.yaw),np.sin(self.yaw)
        rot=np.array([[cy,sy,0.],[-sy,cy,0.],[0.,0.,1.]])
        marks=marks @ rot
        if self.previous is not None:
            lower=(heel[:,2]<toe[:,2]).astype(int)
            translations=(self.previous-marks)[np.arange(2),lower]
            side=int(np.argmin(translations[:,0]) if request<0 else np.argmax(translations[:,0]))
            self.odom+=np.clip(translations[side],[-.03,-.018,-.018],[.03,.018,.018])
        self.previous=marks

    def observe(self,t,edge,width):
        if edge is None or not .60<=edge.x<=1.0:
            self.window.clear()
            return
        self.far_frames+=1
        if edge.center is None or width is None or self.previous is None:
            self.window.clear()
            return
        self.qualified_frames+=1
        if self.frozen:
            return
        # Fix the first tread identity. A later lip at the same range or height
        # does not become the first lip when the robot has already approached it.
        if self.anchor is not None:
            _,held=self.predict(t)
            if held is None or held['front_m']<.60:
                self.frozen=True
                self.window.clear()
                return
            if (abs(held['front_m']-edge.x)>.045 or abs(held['height_m']-edge.target_z)>.025
                    or abs(held['rise_m']-edge.rise)>.018 or abs(held['width_m']-width)>.05
                    or abs(held['yaw_error_rad']+np.arctan(edge.slope))>.10):
                self.identity_rejections+=1
                self.window.clear()
                return
        theta=self.yaw-np.arctan(edge.slope)
        n=np.array([np.cos(theta),np.sin(theta)])
        offset=self.odom[:2]@n+edge.x*np.cos(self.yaw-theta)
        self.window.append([offset,self.odom[2]+edge.target_z,theta,edge.rise,width])
        if len(self.window)!=3:
            return
        obs=np.array(self.window); spread=np.ptp(obs,axis=0)
        if np.any(spread>np.array([.035,.019,.06,.018,.035])):
            return
        self.anchor=(t,self.odom.copy(),np.median(obs,axis=0),spread[0]/2)
        self.updates+=1

    def predict(self,t):
        if self.anchor is None:
            return 'no_anchor',None
        stamp,origin,params,scatter=self.anchor
        age=(t-stamp)*.002
        travel=np.linalg.norm(self.odom[:2]-origin[:2])
        uncert=.010+scatter+.04*travel+.005*age
        ox,oz,theta,rise,width=params
        normal=np.array([np.cos(theta),np.sin(theta)])
        cosine=np.cos(self.yaw-theta)
        if cosine<.70:
            return 'heading',None
        estimate=dict(front_m=float((ox-self.odom[:2]@normal)/cosine),height_m=float(oz-self.odom[2]),
                      yaw_error_rad=float(theta-self.yaw),rise_m=float(rise),width_m=float(width),age_s=float(age),
                      travel_m=float(travel),uncertainty_m=float(uncert))
        status='held'
        if age>1.6: status='expired_time'
        elif travel>.55: status='expired_distance'
        elif uncert>.035: status='expired_uncertainty'
        return status,estimate


def audit(receipt):
    receipt=receipt.resolve()
    meta=json.loads(receipt.read_bytes());dataset=receipt.parent/meta['dataset']['path']
    assert digest(receipt)==receipt.parent.name and digest(dataset)==meta['dataset']['sha256']
    contact=analyze(receipt)
    stereo=StereoEntry(load_config(Path('/workspace/stair-model'))['scene']['camera'])
    with np.load(dataset,allow_pickle=False) as z:
        keys=('action_slot action_episode_tick action_observed_angular action_observed_gravity action_requested_command '
              'action_entry_first_tread_front_m action_entry_first_tread_target_z_m action_command '
              'physics_slot physics_torso_pose physics_foot_pose depth_slot depth_exposure_tick depth_raw_axial_m').split()
        v={k:z[k] for k in keys}
    rows=[]; counts=Counter(); errors={k:[] for k in ('held_dx','held_dz','held_yaw','live_dx','live_dz','paired_live_dx','paired_live_dz','paired_held_dx','paired_held_dz')}
    for slot,lane in enumerate(meta['lanes']):
        obs=Anchor()
        act=np.flatnonzero(v['action_slot']==slot)
        frames=np.flatnonzero(v['depth_slot']==slot); cursor=0
        phys=v['physics_slot']==slot
        torso=np.concatenate((np.float32([lane['initial_state']['torso_pose']]), v['physics_torso_pose'][phys]))
        feet=np.concatenate((np.float32([lane['initial_state']['foot_pose']]), v['physics_foot_pose'][phys]))
        g=lane['course_geometry']['geometry']
        lip=g['start_x_m']; top=g['upper_z_m']-lane['rise_m'] if lane['course']=='down' else lane['rise_m']
        end=contact[slot]['first_stair_contact_tick'] or lane['accepted_ticks']
        mode=Counter(); bad=Counter(); last=None; first_bad=None; last_decision=None
        for j in act:
            t=int(v['action_episode_tick'][j])
            if t>=end: break
            obs.body(relative_feet(torso[t],feet[t]),v['action_observed_gravity'][j],v['action_observed_angular'][j],v['action_requested_command'][j,0])
            while cursor<len(frames) and v['depth_exposure_tick'][frames[cursor]]<=t:
                f=frames[cursor]; te=int(v['depth_exposure_tick'][f]); cursor+=1
                if te<500: continue
                raw=v['depth_raw_axial_m'][f]
                edge,_=stereo.observe(raw,torso[te,3:])
                width=None if edge is None or not .6<=edge.x<=1. else measured_depth_of_tread(stereo,raw,torso[te,3:],edge)
                obs.observe(te,edge,width)
            if obs.anchor is not None:
                _,held_now=obs.predict(t)
                if held_now is None or held_now['front_m']<.60: obs.frozen=True
            if t<500: continue
            # Ground-truth geometry and world root pose enter ONLY the scorer from here on.
            yaw=yaw_of(torso[t,3:]); truth=(lip-torso[t,0])/np.cos(yaw)
            state,held=obs.predict(t)
            last_decision=dict(tick=t,status=state,truth_front_m=float(truth),
                               age_s=held['age_s'] if held else None,travel_m=held['travel_m'] if held else None)
            if not 0.<truth<.50:continue
            mode[state]+=1
            live_x=v['action_entry_first_tread_front_m'][j];live_z=v['action_entry_first_tread_target_z_m'][j]
            truth_z=top-torso[t,2]
            if np.isfinite(live_x):
                errors['live_dx'].append(abs(live_x-truth));errors['live_dz'].append(abs(live_z-truth_z))
            record=dict(tick=t,status=state,truth_front_m=float(truth),truth_target_z_m=float(truth_z),
                        live_dx_m=finite(live_x-truth),live_dz_m=finite(live_z-truth_z),held=held)
            if state=='held':
                ex=float(held['front_m']-truth);ez=float(held['height_m']-truth_z);ey=float(held['yaw_error_rad']+yaw)
                record.update(dx_m=ex,dz_m=ez,dyaw_rad=ey)
                for key,value in (('held_dx',ex),('held_dz',ez),('held_yaw',ey)):errors[key].append(abs(value))
                failed=abs(ex)>.035 or abs(ez)>.019 or abs(ey)>.12
                bad['unsafe_geometry']+=failed
                bad['range_outside_declared_uncertainty']+=abs(ex)>held['uncertainty_m']
                if failed and first_bad is None:first_bad=record
                if np.isfinite(live_x) and np.isfinite(live_z):
                    for key,value in (('paired_live_dx',live_x-truth),('paired_live_dz',live_z-truth_z),
                                      ('paired_held_dx',ex),('paired_held_dz',ez)):
                        errors[key].append(abs(value))
            last=record
        severe=bool(bad['unsafe_geometry']); reach=bool(contact[slot]['first_stair_contact_tick'])
        s=lane['support']; ordered=s['descent_levels'] if lane['course']=='down' else s['ascent_levels']
        rows.append(dict(slot=slot,course=lane['course'],rise_m=lane['rise_m'],going_m=lane['going_m'],
                         first_contact=reach,first_hit=bool(contact[slot]['collision_on_first_stair_contact']),
                         stable_first=ordered>=1,stable_second=ordered>=2,four_initial_flight=ordered==4,
                         safe=bool(lane['success']),outcome=lane['outcome'],visible_far_frames=obs.far_frames,
                         bounded_far_frames=obs.qualified_frames,qualified_anchor_updates=obs.updates,
                         identity_rejections=obs.identity_rejections,
                         blind_decisions=mode,violations_on_held=bad,first_unsafe_held=first_bad,
                         last_blind_decision_before_contact_or_end=last,
                         last_decision_before_contact=last_decision if reach else None))
        counts.update(lanes=1,far_lip_seen=int(obs.far_frames>0),far_bounded_lip=int(obs.qualified_frames>0),
                      three_frame_anchors=int(obs.updates>0),blind_visited=int(bool(mode)),held_in_blind=int(mode['held']>0),
                      unsafe_geometry_when_held=int(severe),contact_reached=int(reach),
                      held_at_last_blind_decision_of_contact_lane=int(bool(reach and last and last['status']=='held')),
                      contact_lanes_with_last_blind_decision=int(bool(reach and last)),
                      held_immediately_before_actual_contact=int(bool(reach and last_decision and last_decision['status']=='held')),
                      held_decisions=mode['held'],held_unsafe_decisions=bad['unsafe_geometry'],
                      front_outside_envelope=bad['range_outside_declared_uncertainty'])
    stats={k:dict(n=len(v),p50=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(np.max(v))) for k,v in errors.items() if len(v)}
    return dict(receipt=str(receipt),receipt_sha256=digest(receipt),dataset_sha256=meta['dataset']['sha256'],spec=SPEC,
                scoring='First-contact and terminal rates describe the unmodified frozen trajectories. A held sample is safe only when longitudinal, vertical and heading truth errors all meet the declared audit limits.',totals=counts,error_stats=stats,lanes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(audit(a.receipt),indent=2,allow_nan=False)+'\n')
