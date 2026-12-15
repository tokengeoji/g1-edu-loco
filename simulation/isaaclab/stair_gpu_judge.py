# Author: Codex
"""Device-resident nine-term stair judge and PhysX contact reduction."""
import numpy as np
import torch
import triton
import triton.language as tl

from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_course import FLOOR, LANDING, MIN_SUPPORT_BODYWEIGHT, SUPPORT_STEPS
from simulation.isaaclab.stair_sequential import EDGE_MARGIN_M, STEP_LOAD, WEIGHTS

REASONS = (None, "hardware_limit_exceeded", "course_exit", "fall", "body_collision", "complete", "deadline")


def _surface_ids(courses):
    return {name: i for i, name in enumerate(sorted({n for c in courses for n in c.surface_names}))}


class SequentialGPUJudge:
    def __init__(self, courses, masses, device):
        self.device = device
        self.ids = torch.arange(len(courses), device=device)
        self.surfaces = _surface_ids(courses)
        routes = [c.up_treads + c.down_treads for c in courses]
        nbox = max(len(c.boxes) for c in courses)
        nstep = max(map(len, routes))

        def tensor(values, dtype):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)

        self.route = tensor([[self.surfaces[n] for n in r] + [0] * (nstep + 1 - len(r)) for r in routes], torch.long)
        self.treads = self.route[:, :-1]
        bounds = tensor([[c.tread_bounds[name] for name in r] for c, r in zip(courses, routes)], torch.float64)
        self.inset_left, self.inset_right = bounds.unbind(2)
        self.route_len = tensor([len(r) for r in routes], torch.long)
        self.box_count = tensor([len(c.boxes) for c in courses], torch.long)
        self.edges = tensor([np.pad(c._edges, (0, nbox-len(c.boxes)), constant_values=np.inf) for c in courses], torch.float64)
        self.heights = tensor([np.pad(c._heights, (0, nbox-len(c.boxes)), mode="edge") for c in courses], torch.float64)
        self.approach = tensor([self.surfaces[c.approach_name] for c in courses], torch.long)
        self.landing = self.surfaces[LANDING]
        self.start = tensor([c.truth["start_x_m"] for c in courses], torch.float64)
        self.left = tensor([c.start_bound for c in courses], torch.float64)
        self.right = tensor([c.truth["landing_end_x_m"] for c in courses], torch.float64)
        self.width = tensor([c.half_width for c in courses], torch.float64)
        self.finish = tensor([c.truth["finish_x_m"] for c in courses], torch.float64)
        self.horizon = tensor([round(c.horizon_s * 500) for c in courses], torch.long)
        self.going = tensor([c.going_m for c in courses], torch.float64)
        self.weight = torch.empty_like(self.going)
        self.tick = torch.zeros_like(self.ids)
        self.level = torch.zeros_like(self.ids)
        self.dwell = torch.zeros_like(self.ids)
        self.start_hold = torch.zeros_like(self.ids)
        self.end_hold = torch.zeros_like(self.ids)
        self.start_paid = torch.zeros_like(self.ids, dtype=torch.bool)
        self.departed = torch.zeros_like(self.start_paid)
        self.destination = torch.zeros_like(self.start_paid)
        self.value_load = self.weight.new_zeros(len(courses), 2)
        self.value_slip_speed = torch.zeros_like(self.value_load)
        self.reached = torch.zeros_like(self.treads, dtype=torch.bool)
        self.previous_action = self.weight.new_zeros(len(courses), 29)
        self.scales = self.weight.new_tensor(tuple(WEIGHTS.values()))
        self.reset(self.ids, masses)

    def reset(self, ids, masses):
        self.weight[ids] = torch.as_tensor(masses, dtype=torch.float64, device=self.device) * 9.81
        for value in (self.tick, self.level, self.dwell, self.start_hold, self.end_hold, self.start_paid,
                      self.departed, self.destination, self.value_load, self.value_slip_speed,
                      self.reached, self.previous_action):
            value[ids] = 0

    def box_index(self, x):
        return torch.minimum(torch.searchsorted(self.edges, x.double().contiguous(), right=True),
                             self.box_count[:, None] - 1)

    def terrain_features(self, foot_pose):
        x = foot_pose[:, :, 0].double()
        index = self.box_index(x)
        next_index = torch.minimum(index + 1, self.box_count[:, None] - 1)
        dx = self.edges.gather(1, index) - x
        dz = self.heights.gather(1, next_index) - foot_pose[:, :, 2]
        return torch.cat((self.going[:, None], torch.stack((dx, dz), -1).flatten(1),
                          self.value_load / self.weight[:, None], self.value_slip_speed,
                          self.value_load.new_zeros(len(x), 4)), dim=1).to(foot_pose.dtype)

    def _policy_costs(self, raw, lane_y, loads, moments, active, admitted):
        # Simplified paper edge term. Count a loaded foot only once, even
        # when several tread pressure centers fall outside the 15 mm inset.
        idx = self.ids[:, None], self.treads
        load = loads[idx]
        x, y = (moments[idx][..., :2] / load.clamp_min(1e-9)[..., None]).unbind(-1)
        threshold = self.weight[:, None] * MIN_SUPPORT_BODYWEIGHT
        support = (load >= threshold[..., None]) & admitted[:, None, None]
        outside = ((x < self.inset_left[..., None]) | (x > self.inset_right[..., None])
                   | ((y - lane_y[:, None, None]).abs() > self.width[:, None, None] - EDGE_MARGIN_M))
        total = loads.sum(dim=1)
        slide = moments[..., 2].sum(dim=1) / total.clamp_min(1e-9)
        delta = (raw.double() - self.previous_action).square().sum(dim=1)
        self.previous_action = torch.where(active[:, None], raw, self.previous_action)
        self.policy_metrics = dict(
            support_feet=support.any(1).sum(1),
            edge_feet=(support & outside).any(1).sum(1),
            slide_speed=torch.where(admitted[:, None] & (total >= threshold), slide, 0.).sum(1),
            action_delta_sq=torch.where(active & (self.tick > 0), delta, 0.),
        )
        return tuple(self.policy_metrics[k] for k in ("edge_feet", "slide_speed", "action_delta_sq"))

    def step(self, candidate, lane_y, loads, speed_force, floor, impact, active, invalid, *, raw=None, moments=None):
        """Classify the attempted tick. A rejected hardware tick charges time without advancing the accepted clock."""
        torso, feet = candidate["torso_pose"], candidate["foot_pose"]
        vel = candidate["torso_vel"]
        xyz = torch.cat((torso[:, None, :3], feet[:, :, :3]), dim=1)
        x = xyz[:, :, 0].double()
        y = (xyz[:, :, 1] - lane_y[:, None]).double()
        inside = ((x >= self.left[:, None]) & (x <= self.right[:, None]) & (y.abs() < self.width[:, None])).all(1)
        root_x = x[:, 0]
        height = self.heights.gather(1, self.box_index(x[:, :1])).squeeze(1)
        upright = (1. - 2. * torso[:, 4:6].square().sum(dim=1)).double()
        admitted = active & ~invalid
        exit_course = admitted & (~inside | floor.bool())
        fall = admitted & ~exit_course & ((upright < .50) | (torso[:, 2] < height + .40))
        collision = admitted & ~exit_course & ~fall & impact.bool()
        walking = admitted & ~(exit_course | fall | collision)
        # Only the first substep of each 20 ms policy interval has an issued
        # action. A rejected first candidate still pays time and action cost.
        if raw is not None:
            costs = self._policy_costs(raw, lane_y, loads, moments, active, admitted)
            time = active
        else:
            time = torch.zeros_like(active)
            costs = (time, time, time)
        self.tick += admitted
        total_load = loads.sum(1)
        self.value_load = torch.where(walking[:, None], total_load, self.value_load)
        self.value_slip_speed = torch.where(walking[:, None], speed_force.sum(1) / total_load.clamp_min(1e-9),
                                            self.value_slip_speed)
        next_tread = self.route[self.ids, self.level]
        self.reached |= walking[:, None] & (loads[self.ids[:, None], self.treads].amax(2) > 0)
        on_route = walking & (self.level < self.route_len)
        supported = loads[self.ids, next_tread].amax(1) >= STEP_LOAD * self.weight
        self.dwell = torch.where(on_route, (self.dwell + 1) * supported, self.dwell)
        stepped = on_route & (self.dwell >= SUPPORT_STEPS)
        self.level += stepped
        self.dwell = torch.where(stepped, 0, self.dwell)
        landing = loads[:, self.landing]
        threshold = MIN_SUPPORT_BODYWEIGHT * self.weight
        at_finish = root_x >= self.finish
        arrived_now = walking & ~self.destination & (self.level == self.route_len) & at_finish & (landing.amax(1) >= threshold)
        self.destination |= arrived_now
        # np.linalg.norm of the original float32 torso vector uses float products,
        # a double dot accumulator, then a float32 square root.
        speed = vel[:, :3].square().double().sum(dim=1).to(vel.dtype).sqrt()
        still = ((upright >= .8) & (speed.double() <= .1)
                 & (vel[:, 5].abs().double() <= .2))
        self.departed |= walking & ((self.level > 0) | (root_x >= self.start))
        standing_start = still & ~self.departed & (loads[self.ids, self.approach].amin(1) >= threshold)
        self.start_hold = torch.where(walking, (self.start_hold + 1) * standing_start, self.start_hold)
        start_now = walking & ~self.start_paid & (self.start_hold == 500)
        self.start_paid |= start_now
        standing_end = self.destination & still & at_finish & (landing.amin(1) >= threshold)
        self.end_hold = torch.where(walking, (self.end_hold + 1) * standing_end, self.end_hold)
        complete = walking & (self.end_hold == 500)
        deadline = walking & ~complete & (self.tick >= self.horizon)
        hardware = active & invalid
        fatal = hardware | exit_course | fall | collision
        reason = (hardware.long() + 2 * exit_course + 3 * fall + 4 * collision + 5 * complete + 6 * deadline)
        flags = torch.stack((stepped, arrived_now, start_now | complete, fatal, time,
                             deadline & ~self.destination, *costs), 1)
        terms = flags * self.scales
        return terms, reason


@triton.jit
def _pair_contacts(force, point, normal, separation, counts, starts, ids, sensors, surface_ids,
                   origin, motion, rotation, lane_z, loads, weighted_speed, moments, floor, impact, invalid,
                   CAP: tl.constexpr, BODIES: tl.constexpr, NS: tl.constexpr, ALL_SURF: tl.constexpr,
                   FLOOR_ID: tl.constexpr, MATERIAL_MOTION: tl.constexpr, TOP_NORMAL: tl.constexpr,
                   BS: tl.constexpr, SAMPLE: tl.constexpr):
    """One block owns one sensor, each (surface, sensor) has a separately indexed PhysX contact list."""
    local_lane = tl.program_id(0)
    lane = tl.load(ids + local_lane)
    body = tl.load(sensors + tl.program_id(1))
    s = tl.arange(0, BS)
    pair = (local_lane * BODIES + body) * NS + s
    count = tl.load(counts + pair, s < NS, other=0)
    first = tl.load(starts + pair, s < NS, other=0)
    surface = tl.load(surface_ids + s, s < NS, other=-1)
    fsum = tl.full((BS,), 0, tl.float64)
    vsum = tl.full((BS,), 0, tl.float64)
    if SAMPLE:
        xsum = tl.full((BS,), 0, tl.float64)
        ysum = tl.full((BS,), 0, tl.float64)
        hsum = tl.full((BS,), 0, tl.float64)
    any_floor = 0
    any_impact = 0
    any_invalid = 0
    offset = 0
    while offset < tl.max(count, 0):
        row = first + offset
        # OOB pointers are reported separately even if the damaged pair would never be scored.
        mask = (offset < count) & (row >= 0) & (row < CAP)
        f = tl.load(force + row, mask=mask, other=0.)
        loaded = mask & (f > 0.)
        if body < 2:
            any_floor |= tl.max((loaded & (surface == FLOOR_ID)).to(tl.int32), 0)
            nz = tl.load(normal + 3*row + 2, loaded, other=0.)
            top = loaded & (nz >= TOP_NORMAL)
            nx = tl.load(normal + 3*row, loaded, other=0.)
            ny = tl.load(normal + 3*row+1, loaded, other=0.)
            px = tl.load(point + 3*row, loaded, other=0.)
            py = tl.load(point + 3*row+1, loaded, other=0.)
            pz = tl.load(point + 3*row+2, loaded, other=0.) - tl.load(lane_z + lane)
            sep = tl.load(separation + row, loaded, other=0.)
            finite = ((tl.abs(f) < float("inf")) & (tl.abs(px) < float("inf")) & (tl.abs(py) < float("inf"))
                      & (tl.abs(pz) < float("inf")) & (tl.abs(nx) < float("inf"))
                      & (tl.abs(ny) < float("inf")) & (tl.abs(nz) < float("inf"))
                      & (tl.abs(sep) < float("inf")))
            foot = lane * 2 + body
            if MATERIAL_MOTION:
                rx = px.to(tl.float64) - tl.load(origin + 3*foot)
                ry = py.to(tl.float64) - tl.load(origin + 3*foot+1)
                rz = pz.to(tl.float64) - tl.load(origin + 3*foot+2)
                m = rotation + 9*foot
                vx = (tl.load(motion + 3*foot) + rx*tl.load(m) + ry*tl.load(m+3) + rz*tl.load(m+6)) / .002
                vy = (tl.load(motion + 3*foot+1) + rx*tl.load(m+1) + ry*tl.load(m+4) + rz*tl.load(m+7)) / .002
                vz = (tl.load(motion + 3*foot+2) + rx*tl.load(m+2) + ry*tl.load(m+5) + rz*tl.load(m+8)) / .002
            else:
                rx = px - tl.load(origin + 3*foot)
                ry = py - tl.load(origin + 3*foot+1)
                rz = pz - tl.load(origin + 3*foot+2)
                wx = tl.load(motion + 6*foot+3)
                wy = tl.load(motion + 6*foot+4)
                wz = tl.load(motion + 6*foot+5)
                vx = tl.load(motion + 6*foot) + (wy*rz - wz*ry)
                vy = tl.load(motion + 6*foot+1) + (wz*rx - wx*rz)
                vz = tl.load(motion + 6*foot+2) + (wx*ry - wy*rx)
            dot = vx*nx + vy*ny + vz*nz
            tx, ty, tz = vx - dot*nx, vy - dot*ny, vz - dot*nz
            speed = tl.sqrt(tx*tx + ty*ty + tz*tz)
            any_invalid |= tl.max((loaded & ~(finite & (speed < float("inf")))).to(tl.int32), 0)
            # Match the CPU ledger's addition order even at the tread support threshold.
            fsum += tl.where(top, f.to(tl.float64), 0.)
            vsum += tl.where(top, f.to(tl.float64) * speed.to(tl.float64), 0.)
            if SAMPLE:
                xsum += tl.where(top, f.to(tl.float64) * px.to(tl.float64), 0.)
                ysum += tl.where(top, f.to(tl.float64) * py.to(tl.float64), 0.)
                horizontal = tl.sqrt(vx*vx + vy*vy)
                hsum += tl.where(top, f.to(tl.float64) * horizontal.to(tl.float64), 0.)
        else:
            any_impact |= tl.max(loaded.to(tl.int32), 0)
            any_invalid |= tl.max((mask & ~(tl.abs(f) < float("inf"))).to(tl.int32), 0)
        offset += 1
    if body < 2:
        out = (lane * ALL_SURF + surface)*2 + body
        tl.store(loads + out, fsum, mask=s < NS)
        tl.store(weighted_speed + out, vsum, mask=s < NS)
        if SAMPLE:
            tl.store(moments + out*3, xsum, mask=s < NS)
            tl.store(moments + out*3 + 1, ysum, mask=s < NS)
            tl.store(moments + out*3 + 2, hsum, mask=s < NS)
        if any_floor:
            tl.atomic_or(floor + lane, 1)
    elif any_impact:
        tl.atomic_or(impact + lane, 1)
    if any_invalid:
        tl.atomic_or(invalid + lane, 1)


def _rotation(q):
    w, x, y, z = q.double().unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).unflatten(-1, (3, 3))


class PhysXContactReducer:
    def __init__(self, env):
        self.env = env
        # The CPU oracle compares the individual float32 normal against a Python float.
        rounded = np.float32(MIN_TOP_NORMAL_Z)
        self.top_threshold = float(np.nextafter(rounded, np.float32(np.inf))
                                   if float(rounded) < MIN_TOP_NORMAL_Z else rounded)
        self.surfaces = _surface_ids(env.courses)
        self.body_count = len(env.terrain_sensor_links)
        sensors = [i for i, n in enumerate(env.terrain_sensor_links)
                   if i < 2 or n in ("torso_link", "pelvis") or n.startswith("waist_")]

        def indices(values):
            return torch.tensor(values, dtype=torch.int32, device=env.device)

        self.sensors = indices(sensors)
        self.groups = [(indices(ids), indices([self.surfaces[n] for n in names]), view)
                       for names, ids, view in env.contact_views]

    def read(self, before, candidate, hardware_failed=None, *, sample=False):
        env = self.env
        material = env.slip_estimator == MATERIAL
        state = before if env.slip_estimator == LEGACY else candidate
        origin = state["foot_pose"][:, :, :3].contiguous()
        if material:
            origin = origin.double()
            motion = origin - before["foot_pose"][:, :, :3].double()
            r0 = _rotation(before["foot_pose"][:, :, 3:])
            r1 = _rotation(candidate["foot_pose"][:, :, 3:])
            rotation = (r1 @ (r1-r0).transpose(-1, -2)).contiguous()
        else:
            motion = state["foot_vel"].contiguous()
            rotation = origin  # Unused in twist modes.
        loads = torch.zeros((env.count, len(self.surfaces), 2), device=env.device, dtype=torch.float64)
        weighted_speed = torch.zeros_like(loads)
        self.moments = loads.new_zeros((*loads.shape, 3)) if sample else None
        floor, impact, invalid = torch.zeros((3, env.count), device=env.device, dtype=torch.int32).unbind()
        for ids, surfaces, view in self.groups:
            force, point, normal, separation, counts, starts = view.get_contact_data(dt=.002)
            cap = force.shape[0]
            bad_pair = (counts > 0) & ((starts < 0) | (starts + counts > cap))
            torch._assert_async((counts.sum() < cap) & ~bad_pair.any(), "PhysX contact buffer saturated or misindexed")
            _pair_contacts[(len(ids), len(self.sensors))](
                force, point, normal, separation, counts, starts, ids, self.sensors, surfaces,
                origin, motion, rotation, env.lane_z_t, loads, weighted_speed, self.moments, floor, impact, invalid,
                cap, self.body_count, len(surfaces), len(self.surfaces), self.surfaces[FLOOR], material,
                self.top_threshold, triton.next_power_of_2(len(surfaces)), sample, num_warps=1, enable_fp_fusion=False)
        admitted = env.active_t if hardware_failed is None else (env.active_t & ~hardware_failed)
        torch._assert_async(~(invalid.bool() & admitted).any(), "Nonfinite terrain contacts")
        return loads, weighted_speed, floor.bool(), impact.bool()
