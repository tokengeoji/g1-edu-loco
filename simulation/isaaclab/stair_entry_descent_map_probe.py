# Author: Codex (IIC)
"""Identify the first descending tread in live control and recorded stereo sequences."""
import numpy as np

from simulation.isaaclab.stair_entry_readiness import Edge, _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v2 import measured_depth_of_tread


class OpticalMapProbe:
    def __init__(self):
        self.prev = None
        self.height = None
        self.offsets = None
        self.base_offsets = None
        self.readback = None
        self.crossed = np.zeros(2, dtype=bool)
        self.seen_air = np.zeros(2, dtype=bool)
        self.consecutive = np.zeros(2, dtype=int)
        self.last_foot_sample = None
        self.last_foot_tick = None
        self.toe_gap = np.full(2,np.nan)

    def capture(self, gate, frame, quat, slot=0):
        stereo = gate.stereo
        up = _rotate(quat * [1,-1,-1,-1], np.array([0.,0.,1.]))
        basis = _level_basis(up)
        rays = stereo.rays @ basis
        origin = stereo.mount @ basis
        points = np.where(np.isfinite(frame[::-1]),frame[::-1],np.nan)[...,None]*rays+origin
        x,y,z=points.transpose(2,0,1)
        # At fixed rays, static horizontal terrain patches translate in height by
        # a common amount when the torso rises or falls. Reject ambiguity across
        # widely separated columns and frames with weak consensus.
        planar = np.isfinite(z[1:]) & (abs(z[1:]-z[:-1])<.007)
        grid = np.where(planar,z[1:],np.nan)
        if self.height is not None:
            differences = grid-self.prev
            diffs = differences[np.isfinite(differences)]
            if len(diffs)<80:
                self.height=None
            else:
                shift = np.median(diffs)
                agree = abs(differences-shift)<.005
                bands = [agree[:,s:s+16].sum() for s in (0,16,32,48)]
                if abs(shift) > .042 or agree.sum()<.55*len(diffs) or sum(n>=10 for n in bands)<3:
                    self.height=None
                else:
                    self.height+=shift
        self.prev=grid
        self.readback=None
        target = gate.tread[slot]
        e=gate.edge[slot]
        if target is None or e is None or e.rise>=0:
            return
        norm=np.hypot(1.,e.slope)
        if abs(e.x-target.front)<.065 and abs(e.target_z-target.target_z)<.02 and gate.tread_depth[slot] is not None:
            depth=gate.tread_depth[slot]
            # Learn the actual second height and step depth while both following
            # treads are observable. Search for a horizontal patch immediately
            # beyond the rear edge of the measured first tread.
            next_x=e.x+depth*norm
            k=(x[1:]-e.slope*y[1:]-next_x)/norm
            mask=(planar & (k>.005) & (k<.36) & (abs(y[1:]+e.slope*x[1:])/norm<.37)
                  & (z[1:]<e.target_z-.032))
            if mask.sum()>=6:
                zs=z[1:][mask]
                # Closest lower horizontal patch after the observed back edge.
                level=np.quantile(zs,.82)
                inlier=mask & (abs(z[1:]-level)<.012)
                if inlier.sum()>=6 and np.ptp(y[1:][inlier])>.23:
                    z2=float(np.median(z[1:][inlier]))
                    e2=Edge(next_x,e.slope,e.center,z2-e.target_z,z2)
                    depth2=measured_depth_of_tread(stereo,frame,quat,e2)
                    if depth2 is not None:
                        self.offsets=[0.,depth,depth+depth2]
                        self.base_offsets=[-e.rise,0.,e2.rise]
                        self.height=e.target_z
        if self.height is None or self.offsets is None:
            return
        # A label requires independent optical continuity of the approach plane
        # and observed longitudinal spacing. Match against earlier measured
        # treads without assuming uniform steps or reading course metadata.
        source_height=e.target_z-e.rise
        candidates=[j for j in range(3) if abs(source_height-self.height-self.base_offsets[j])<.016
                    and abs(e.x-target.front-self.offsets[j]*norm)<.115]
        if len(candidates)==1:
            ordinal=candidates[0]
            front=e.x-self.offsets[ordinal]*norm
            self.readback=dict(front=front,back=front+self.offsets[1]*norm,
                               z=source_height-self.base_offsets[ordinal],rise=-self.base_offsets[0],
                               slope=e.slope,ordinal=ordinal+1, capture_tick=gate.frame_tick, center=e.center)

    def checks(self, gate, t, local_feet, gravity, angular, request, diagnostics):
        read=self.readback
        if read is None or t-read["capture_tick"]>25 or request[0]<=0 or np.linalg.norm(angular[:2])>=1.7:
            return [False,False]
        basis=_level_basis(-gravity)
        pos=local_feet[:,:3]
        q=local_feet[:,3:]
        toe=(pos+_rotate(q,np.array([.145,0.,-.028])))@basis
        heel=(pos+_rotate(q,np.array([-.050,0.,-.035])))@basis
        lead=toe[:,0]-read["slope"]*toe[:,1]
        rear=heel[:,0]-read["slope"]*heel[:,1]
        mid=.5*(lead+rear)
        sole=np.minimum(toe[:,2]-.005,heel[:,2])
        self.crossed |= (lead>=read["front"]) & (lead<read["back"]-.015) & (sole>=read["z"]-.025)
        qualifying=[]
        for side,check in enumerate(diagnostics):
            other=1-side
            inside=(read["front"]+.025<mid[side]<read["back"]-.025 and lead[side]<read["back"]+.015)
            departure=(rear[other]<read["front"]+.025 and abs(sole[other]-read["z"]+read["rise"])<.02)
            qualifying.append(bool(self.crossed[side] and inside and check["stationary"] and departure
                                   and abs(check["height_error_m"])<.019 and abs(sole[side]-read["z"])<.015))
        return qualifying

    def optical_foot_samples(self, feet, quat, tick):
        """Three new depth exposures after an observed swing above the first tread."""
        read = self.readback
        if read is None or read["center"] is None:
            self.clear_foot_sequence()
            return
        up = _rotate(quat * [1,-1,-1,-1], np.array([0.,0.,1.]))
        basis = _level_basis(up)
        slope = read["slope"]
        norm = np.hypot(1.,slope)
        # The enabled G1 foot colliders are one sole box and five spheres,
        # measured in the ankle-roll frame from the same USD as the live guard.
        local = [[-.05,-.025,-.03],[-.05,.025,-.03],[.12,-.03,-.03],[.12,.03,-.03],[.14,0.,-.028]]
        local.extend([[.035+x, y, -.016+z] for x in (-.075,.075) for y in (-.030,.030) for z in (-.0075,.0075)])
        radii = np.r_[np.full(5,.005),np.zeros(8)]
        world = (feet[:,None,:3]+_rotate(feet[:,None,3:],np.array(local)[None]))@basis
        longitudinal = (world[:,:,0]-slope*world[:,:,1]-read["front"])/norm
        lateral = (world[:,:,1]+slope*world[:,:,0])/norm - read["center"]
        # Require the ankle/arch over the measured rectangle, and that a lowest
        # sole point over its interior reaches the registered plane.
        center = world[:,5:,:].mean(axis=1)
        arch_u = (center[:,0]-slope*center[:,1]-read["front"])/norm
        arch_v = (center[:,1]+slope*center[:,0])/norm - read["center"]
        width = (read["back"]-read["front"])/norm
        over = (longitudinal>.012) & (longitudinal<width-.012) & (abs(lateral)<.30)
        gap = np.min(np.where(over, world[:,:,2]-radii[None]-read["z"],np.inf),axis=1)
        # From visible motion above the first-tread interior to a stationary
        # sole near its surface. Absolute location excludes the second tread.
        self.toe_gap = world[:,4,2] - read["z"]
        self.seen_air |= np.isfinite(gap) & (gap>.024) & (gap<.25)
        sample=np.stack((arch_u,arch_v,gap),axis=1)
        if self.last_foot_sample is not None and tick-self.last_foot_tick<=20:
            # Apparent lateral/longitudinal motion contains quantized ray/edge error.
            drift=np.linalg.norm(sample[:,:2]-self.last_foot_sample[:,:2],axis=1)
            valid=(self.seen_air & (arch_u>.015) & (arch_u<width-.015) & (abs(arch_v)<.30)
                   & (abs(gap)<.004) & (drift<.025))
            self.consecutive=np.where(valid,self.consecutive+1,0)
        else:
            self.consecutive[:]=0
        self.last_foot_tick=tick
        self.last_foot_sample=sample

    def clear_foot_sequence(self):
        """An unlocalized or unobserved foot must produce a new airborne witness."""
        self.seen_air[:] = False
        self.consecutive[:] = 0
        self.last_foot_sample = None
        self.last_foot_tick = None
        self.toe_gap[:] = np.nan
