# Author: Codex (IIC)
"""Approach-edge observations from a rectified forward depth image, in a level camera frame."""
import numpy as np


def _level_points(depth, fx, fy, cx, cy):
    v, u = np.indices(depth.shape, dtype=np.float32)
    optical = np.stack(((u-cx)*depth/fx, (v-cy)*depth/fy, depth), axis=-1)
    # The mounted forward camera looks down. Local tread and floor normals select
    # the up axis by consensus; no live world orientation or terrain data enter.
    points = optical[::5, ::5]
    normals = np.cross(points[2:, 1:-1] - points[:-2, 1:-1], points[1:-1, 2:] - points[1:-1, :-2])
    lengths = np.linalg.norm(normals, axis=2)
    with np.errstate(invalid='ignore', divide='ignore'):
        normals /= lengths[..., None]
    nominal_up = np.array([0., -.674, -.739])
    valid = (normals @ nominal_up > .92) & (lengths > 1e-5)
    if np.count_nonzero(valid) < 100:
        return None
    up = np.median(normals[valid], axis=0)
    up /= np.linalg.norm(up)
    forward = np.array([0., 0., 1.]) - up * up[2]
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    return optical @ np.stack((forward, left, up)).T


def _boundary_candidates(points, floor):
    witnesses = []
    for u in range(12, points.shape[1]-12, 4):
        ray = points[::-1, u]
        z = ray[:, 2] - floor
        ground = np.flatnonzero(np.abs(z) < .004)
        if len(ground) < 4:
            continue
        # A finite level change in front of a visible approach patch witnesses
        # the boundary. Border pixels and missing rays alone cannot witness it.
        for idx in ground:
            after = z[idx+1:idx+17]
            raised = np.flatnonzero(np.abs(after) > .022)
            if len(raised) < 4 or raised[0] > 10:
                continue
            end = idx + 1 + raised[0]
            if np.any(np.abs(z[idx+1:end]) < .004):
                continue
            earlier = z[max(0, idx-8):idx]
            if np.sum(np.abs(earlier) < .004) < 4 or ray[idx, 0] < .12:
                continue
            witnesses.append([*ray[idx, :2], np.sign(np.nanmedian(after[raised]))])
            break
    return np.asarray(witnesses)


def _fit_edge(witnesses):
    # Each image column casts one vote; require a line supported across the view.
    x, y, sign = witnesses.T
    best = None
    for slope in np.linspace(-.65, .65, 81):
        intercept = x - slope*y
        for direction in (-1., 1.):
            ix = sign == direction
            if np.count_nonzero(ix) < 12:
                continue
            count, edges = np.histogram(intercept[ix], bins=np.arange(.09, 3.03, .016))
            k = int(np.argmax(count))
            agree = ix & (np.abs(intercept - (edges[k]+.008)) < .016)
            if np.count_nonzero(agree) < 12 or np.ptp(y[agree]) < .20:
                continue
            if best is None or agree.sum() > best.sum():
                best = agree
    if best is None:
        return None
    slope, intercept = np.polyfit(y[best], x[best], 1)
    normal = np.array([1., -slope]) / np.hypot(1., slope)
    return normal, float(intercept * normal[0]), int(np.median(sign[best])), int(best.sum())


def _side_boundaries(points, normal, distance):
    # A tread side must have a visible lower return beyond the surface and a
    # consistent tangent coordinate along the run. Never infer the second side
    # from a nominal staircase width or from the cropped field of view.
    tangent = np.array([-normal[1], normal[0]])
    xy, z = points[..., :2], points[..., 2]
    s, t = xy @ normal, xy @ tangent
    width = z.shape[1]
    found = []
    for direction in (-1, 1):
        candidates = []
        # Witness across a small stereo-occlusion gap; use the last tread pixel
        # and require a farther/lower observed surface. Do not bridge image edges.
        for du in (1, 3, 6, 10):
            inner, outer = (slice(du, width), slice(0, -du)) if direction > 0 else (slice(0, -du), slice(du, width))
            local = (s[:,inner] > distance+.04) & (s[:,inner] < distance+1.2)
            lower = z[:,inner] - z[:,outer] > .028
            outward = (t[:,outer] - t[:,inner]) * direction > 0
            local &= lower & outward
            # A horizontal surface immediately inside a candidate rules out a
            # vertical face below the side edge. Account for image orientation.
            inward = np.roll(z, -direction*2, axis=1)[:,inner]
            local &= np.abs(z[:,inner]-inward) < .003
            if direction > 0:
                local[:, -2:] = False
            else:
                local[:, :2] = False
            rr, cc = np.where(local)
            if len(rr):
                candidates.append(np.stack((s[:,inner][rr,cc], t[:,inner][rr,cc]), axis=1))
        if not candidates:
            found.append(None)
            continue
        samples = np.vstack(candidates)
        # Distinct longitudinal cells avoid counting one crossing many times.
        cells = np.unique(np.floor(samples/.012).astype(int), axis=0)
        bands, counts = np.unique(cells[:,1], return_counts=True)
        k = int(np.argmax(counts))
        band = bands[k]
        selected = samples[np.abs(samples[:, 1]-(band+.5)*.012) < .013]
        if counts[k] < 10 or np.ptp(selected[:,0]) < .15:
            found.append(None)
        else:
            found.append(float(np.median(selected[:,1])))
    return found


def estimate_entry(depth_m, fx, fy, cx, cy, *, support_z_m=None, diagnostic_unanchored=False):
    """Return the closest approach boundary and, when both sides are visible, its midpoint.

    Positive heading and center point left from the level optical forward axis.
    Distance is perpendicular to the edge, all distances from the optical origin.
    Safe use requires an independent level support height relative to the camera.
    The diagnostic flag reproduces the ambiguous single-frame, depth-only candidate.
    """
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2 or not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError('expected a rectified depth image and valid focal lengths')
    result = dict(distance_m=None, normal_heading_deg=None, center_m=None,
                  side_m=[None, None], direction=None, witness_columns=0, status='no_horizontal_support')
    if support_z_m is None and not diagnostic_unanchored:
        result['status'] = 'support_height_unavailable'
        return result
    points = _level_points(depth, fx, fy, cx, cy)
    if points is None:
        return result
    x, y, z = points.transpose(2, 0, 1)
    near = (x > .10) & (x < .48) & (np.abs(y) < .17) & np.isfinite(z) & (z < -.60)
    if support_z_m is not None:
        # Keep the segment anchored to the surface supporting the robot. A
        # dominant patch on the next tread can otherwise shift the edge one step.
        near &= np.abs(z - support_z_m) <= .012
    if np.count_nonzero(near) < 100:
        return result
    levels, counts = np.unique(np.rint(z[near]/.007).astype(int), return_counts=True)
    seed = levels[np.argmax(counts)]*.007
    floor = np.median(z[near & (np.abs(z-seed) < .010)])
    witnesses = _boundary_candidates(points, floor)
    result['status'] = 'no_witnessed_front'
    line = _fit_edge(witnesses) if len(witnesses) >= 12 else None
    if line is None:
        return result
    normal, distance, direction, count = line
    sides = _side_boundaries(points, normal, distance)
    center = None
    if None not in sides and sides[0] < sides[1]:
        center = sum(sides)/2
    result.update(distance_m=distance, normal_heading_deg=float(np.degrees(np.arctan2(normal[1],normal[0]))),
                  center_m=center, side_m=sides, direction='up' if direction > 0 else 'down',
                  witness_columns=count, status='both_sides' if center is not None else 'side_unobserved')
    return result
