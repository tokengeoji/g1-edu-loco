"""Training reward for clean support with the entire G1 sole inside the first rising tread."""
from itertools import product

import numpy as np

from simulation.isaaclab.stair_first_step_credit import toe_positions


PROFILE = "heel-past-lip-v1"
INSIDE_MARGIN_M = .015
MAX_BONUS = .10


def footprint_points(shapes):
    """Represent each box by its eight vertices and each sphere by its center and world radius."""
    points = []
    for foot in shapes:
        landmarks = []
        for linear, shift, size, sphere in foot:
            if sphere:
                landmarks.append((*shift, size * np.linalg.norm(linear[0])))
            else:
                for sign in product((-1, 1), repeat=3):
                    landmarks.append((*((size * np.array(sign)) @ linear + shift), 0.))
        points.append(np.asarray(landmarks))
    return points


class FirstTreadPlacement:
    def __init__(self, courses, shapes):
        self.points = footprint_points(shapes)
        self.bounds = []
        for course in courses:
            if course.up_treads:
                tread = next(box for box in course.boxes if box["name"] == course.up_treads[0])
                x, half = tread["pos"][0], tread["size"][0]
                self.bounds.append((x - half, x + half))
            else:
                self.bounds.append(None)
        self.finished = np.array([box is None for box in self.bounds])
        self.min_margin = np.full((len(courses), 2), np.inf)

    def reward(self, slot, tracker, pose, contacts):
        if self.finished[slot]:
            return 0.
        first = tracker.course.up_treads[0]
        if (tracker.outcome or tracker.forbidden_contact or (tracker.slip and tracker.slip.witness)
                or any(c.normal_n > 0 and c.surface not in (first, tracker.course.approach_name) for c in contacts)):
            self.finished[slot] = True
            return 0.
        order = tracker.up
        counting = order.consecutive[0] > 0
        margins = self.min_margin[slot]
        margins[~counting] = np.inf
        front, back = self.bounds[slot]
        for foot in np.flatnonzero(counting):
            points = self.points[foot]
            current = np.broadcast_to(pose[foot], (len(points), 7))
            x = toe_positions(current, points[:, :3])[:, 0]
            clearance = min(np.min(x - points[:, 3]) - front, back - np.max(x + points[:, 3]))
            margins[foot] = min(margins[foot], clearance)
        if not order.levels:
            return 0.
        self.finished[slot] = True
        # One bonus at the first ordered 40 ms support. Include every tick of that
        # support, and both edges, so rolling off or sliding farther earns no bonus.
        qualified_now = order.arrived[0] == tracker.tick
        depth = margins[qualified_now].max()
        return float(MAX_BONUS * np.clip(depth / INSIDE_MARGIN_M, 0., 1.))
