# Author: Codex (IIC)
"""Selectable, world-fixed PhysX courses for a single Isaac Gym G1."""

import math

import numpy as np


DEFAULTS = {"flat": {}, "stairs": {"steps": 4, "step_height": .15, "step_depth": .35},
            "ramp": {"slope_deg": 12.}}


def _mesh(profile, center_y, width):
    """Extrude an ascending X/Z profile into a closed, outward-facing collision mesh."""
    y0, y1 = center_y - width / 2, center_y + width / 2
    bottom = -0.03  # Sink the base slightly below the existing ground plane.
    outline = [(profile[0][0], bottom), *profile, (profile[-1][0], bottom)]
    vertices = []
    triangles = []

    def quad(a, b, c, d):
        index = len(vertices)
        vertices.extend((a, b, c, d))
        triangles.extend(((index, index + 1, index + 2), (index, index + 2, index + 3)))

    for (x0, z0), (x1, z1) in zip(outline, outline[1:] + outline[:1]):
        quad((x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0))
        if x1 > x0:
            quad((x0, y0, bottom), (x1, y0, bottom), (x1, y0, z1), (x0, y0, z0))
            quad((x0, y1, bottom), (x0, y1, z0), (x1, y1, z1), (x1, y1, bottom))

    vertices = np.asarray(vertices, np.float32)
    triangles = np.asarray(triangles, np.uint32)
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    if np.any(np.all(normals == 0, axis=1)):
        raise ValueError("Course dimensions are too small for the PhysX mesh precision.")
    return vertices, triangles


class TerrainCourses:
    """Install ground meshes before PhysX prepares its GPU articulation contact buffers."""

    def __init__(self, gym, sim, gymapi, extra=None):
        self._courses = {}
        lanes = [(name, DEFAULTS[name], y) for name, y in (("flat", 0.), ("stairs", 4.), ("ramp", -4.))]
        if extra is not None:
            name, custom = extra
            settings = self._settings(name, custom)
            if settings != DEFAULTS[name]:
                lanes.append((name, settings, 8.))
        for name, settings, center_y in lanes:
            key = (name, *settings.values())
            truth, mesh = self._geometry(name, settings, center_y)
            if mesh is not None:
                vertices, triangles = mesh
                params = gymapi.TriangleMeshParams()
                params.nb_vertices, params.nb_triangles = len(vertices), len(triangles)
                params.static_friction = params.dynamic_friction = 1.
                params.restitution = 0.
                gym.add_triangle_mesh(sim, vertices.ravel(), triangles.ravel(), params)
            self._courses[key] = truth

    @staticmethod
    def _geometry(name, settings, center_y):
        truth = {"terrain": name, "ground_z_m": 0., "spawn_xy_m": [0., center_y]}
        if name == "flat":
            return truth, None
        start, width = .85, 1.30
        if name == "stairs":
            steps, rise, going = settings["steps"], settings["step_height"], settings["step_depth"]
            if max(going, rise) * steps >= 1e10:
                raise ValueError("Staircase dimensions exceed the simulation range.")
            profile = []
            for i in range(steps):
                x = start + i * going
                profile.extend(((x, i * rise), (x, (i + 1) * rise)))
            end, height = start + steps * going, steps * rise
            truth.update(step_count=steps, riser_height_m=rise, going_m=going)
        else:
            angle, length = settings["slope_deg"], 1.40
            if angle >= 90:
                raise ValueError("slope_deg must be less than 90 degrees.")
            end, height = start + length, length * math.tan(math.radians(angle))
            if height >= 1e10:
                raise ValueError("Ramp height exceeds the simulation range.")
            profile = [(start, 0.), (end, height)]
            truth.update(angle_deg=angle)
        landing_end = end + 1.
        # The upper stair tread and the landing form one continuous horizontal surface.
        profile.append((landing_end, height))
        truth.update(start_x_m=start, end_x_m=end, center_y_m=center_y, width_m=width,
                     finish_x_m=end + .10, landing_z_m=height, landing_end_x_m=landing_end)
        return truth, _mesh(profile, center_y, width)

    @staticmethod
    def _settings(terrain, settings):
        if terrain not in DEFAULTS:
            raise ValueError("Choose flat, stairs or ramp.")
        options = DEFAULTS[terrain].copy()
        for key, value in settings.items():
            if key not in options:
                raise ValueError(f"{key} is not a parameter for {terrain}.")
            if key == "steps":
                if type(value) is not int or not 1 <= value <= 128:
                    raise ValueError("steps must be an integer from 1 to 128.")
            elif type(value) not in (int, float) or not 0 < value < 1e10:
                raise ValueError(f"{key} must be a positive finite measurement within the simulation range.")
            options[key] = value
        return options

    def installed(self, terrain, **settings):
        options = self._settings(terrain, settings)
        key = (terrain, *options.values())
        if key in self._courses:
            return True
        # Validate the candidate before the caller closes the current viewer or physics scene.
        self._geometry(terrain, options, 8.)
        return False

    def select(self, terrain, **settings):
        options = self._settings(terrain, settings)
        truth = self._courses.get((terrain, *options.values()))
        if truth is None:
            raise ValueError("Custom dimensions require preparing a new PhysX scene.")
        return dict(truth, spawn_xy_m=list(truth["spawn_xy_m"]))
