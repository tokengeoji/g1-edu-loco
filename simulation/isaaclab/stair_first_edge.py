# Author: Codex (IIC)
"""Read-only toe measurements at the first edge of a strict low-ascent trial."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from simulation.isaaclab.stair_contacts import FOOT_NAMES
from simulation.isaaclab.stair_entry_readiness import _rotate


class SoleGeometry:
    """Collider vertices and spheres expressed in one ankle-link frame."""

    def __init__(self, shapes):
        centers, radii, spheres = [], [], []
        for linear, shift, size, sphere in shapes:
            if sphere:
                spheres.append(len(centers))
                centers.append(shift)
                radii.append(size * np.linalg.norm(linear[0]))
            else:
                corners = np.array(list(product((-size, size), repeat=3)))
                centers.extend(corners @ linear + shift)
                radii.extend([0.] * len(corners))
        self.centers = np.asarray(centers)
        self.radii = np.asarray(radii)
        self.toe = max(spheres, key=lambda index: self.centers[index, 0])

    def measure(self, poses):
        world = poses[:, None, :3] + _rotate(poses[:, None, 3:], self.centers)
        bottom = world[..., 2] - self.radii
        front = world[..., 0] + self.radii
        return np.column_stack((front[:, self.toe], bottom[:, self.toe],
                                front.max(axis=1), bottom.min(axis=1)))


@dataclass
class Peak:
    tick: float
    z: float
    distance: float


class EdgeLane:
    """Track the leading toe and the immediately preceding unsupported swing."""

    def __init__(self, edge):
        self.edge = edge
        self.previous = None
        self.seen_load = [False, False]
        self.peaks = [None, None]
        self.arrival = None
        self.last_tick = 0

    def peak(self, side, tick, sample, prior):
        if self.seen_load[side] and (prior is None or sample[3] > prior.z):
            return Peak(tick, float(sample[3]), float(self.edge - sample[2]))
        return prior

    def update(self, tick, values, top_load, threshold, hit=None):
        if tick != self.last_tick + 1:
            raise ValueError("Missing accepted physics tick in first-edge measurement")
        self.last_tick = tick
        events = []
        if self.previous is not None:
            for side in range(2):
                prev, curr = self.previous[side], values[side]
                if prev[0] < self.edge <= curr[0]:
                    fraction = (self.edge - prev[0]) / (curr[0] - prev[0])
                    events.append((float(fraction), side, 'crossing_interpolated'))
        if hit and hit['accepted_tick'] == tick and hit.get('link') in FOOT_NAMES:
            if hit['surface'] == 'iic_tread_1' and abs(hit['point_w'][0] - self.edge) <= .001:
                events.append((1., FOOT_NAMES.index(hit['link']), 'edge_contact_tick'))
        if events:
            fraction, side, kind = min(events)
            current = values[side]
            sample = current if kind == 'edge_contact_tick' else self.previous[side] + fraction * (current - self.previous[side])
            when = tick - 1 + fraction
            peak = self.peaks[side]
            if kind == 'crossing_interpolated' and top_load[side] < threshold:
                peak = self.peak(side, when, sample, peak)
            self.arrival = dict(method=kind, foot=FOOT_NAMES[side], tick=float(when),
                                toe_z_at_edge_m=float(sample[1]),
                                max_sole_z_m=peak.z if peak else None,
                                peak_to_edge_m=peak.distance if peak else None,
                                peak_to_edge_ms=2 * (when - peak.tick) if peak else None)
            return
        for side in range(2):
            if top_load[side] >= threshold:
                self.seen_load[side] = True
                self.peaks[side] = None
            else:
                self.peaks[side] = self.peak(side, tick, values[side], self.peaks[side])
        self.previous = values.copy()

    def report(self, reason, hit):
        result = dict(method='censored', foot=None, tick=None, toe_z_at_edge_m=None,
                      max_sole_z_m=None, peak_to_edge_m=None, peak_to_edge_ms=None)
        if self.arrival:
            result.update(self.arrival)
        hit = hit or {}
        first = hit.get('surface') == 'iic_tread_1'
        result.update(edge_x_m=self.edge, outcome=reason,
                      first_tread_contact_point_w_m=hit['point_w'] if first else None,
                      first_tread_contact_foot=hit['link'] if first and hit.get('link') in FOOT_NAMES else None,
                      first_tread_contact_tick=hit['accepted_tick'] if first else None)
        return result


class FixedFirstEdge:
    def __init__(self, courses, shapes):
        self.geometry = [SoleGeometry(foot) for foot in shapes]
        self.lanes = {i: EdgeLane(course.truth['start_x_m']) for i, course in enumerate(courses)
                      if course.kind == 'up' and course.rise_m in (.05, .065)}

    def observe(self, env, admitted, poses, contacts):
        slots = [i for i, lane in self.lanes.items() if admitted[i] and lane.arrival is None]
        if not slots:
            return
        geometry = np.stack([foot.measure(poses[slots, side]) for side, foot in enumerate(self.geometry)], axis=1)
        for row, slot in enumerate(slots):
            load = [0., 0.]
            for contact in contacts[slot]:
                if contact.is_top:
                    load[contact.foot] += contact.normal_n
            tracker = env.trackers[slot]
            self.lanes[slot].update(int(env.accepted_ticks[slot]), geometry[row], load, tracker.threshold,
                                    tracker.forbidden_contact)
