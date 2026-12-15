# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_entry_readiness import Edge, StairEntryReadiness, StereoEntry


CAMERA = {
    "pattern_cfg": {"height": 36, "width": 64, "focal_length": 1.,
                    "horizontal_aperture": 1.9829685, "vertical_aperture": 1.1152440},
    "offset": {"pos": [.0487989, .01, .4378030], "rot": [.91353676, .00436331, .40673664, 0.]},
}


def render_flight(stereo, *, rise, edge=.73, yaw=.09, lateral=.04):
    """Independent axial depth for level steps plus an explicit leading vertical face."""
    rays = stereo.rays[::-1]
    c, s = np.cos(yaw), np.sin(yaw)
    axis = np.array([c, -s, 0.])
    tangent = np.array([s, c, 0.])
    origin = stereo.mount
    along, sideways = rays @ axis, rays @ tangent
    ox, oy = origin @ axis, origin @ tangent + lateral
    candidates = []
    for idx in range(4):
        z = -.84 + rise*idx
        a = -5. if idx == 0 else edge + (idx-1)*.27
        b = edge + idx*.27
        t = (z-origin[2]) / rays[:, :, 2]
        x, y = ox+t*along, oy+t*sideways
        candidates.append(np.where((t > 0) & (a <= x) & (x <= b) & (abs(y) <= .65), t, np.inf))
        v = (b-ox)/along
        zhit = origin[2]+v*rays[:, :, 2]
        candidates.append(np.where((v > 0) & (abs(oy+v*sideways) <= .65)
                                   & (zhit >= min(z, z+rise)) & (zhit <= max(z, z+rise)), v, np.inf))
    ground = (-1.42-origin[2])/rays[:, :, 2]
    candidates.append(np.where(ground > 0, ground, np.inf))
    return np.minimum.reduce(candidates)


class StereoTest(unittest.TestCase):
    def test_rise_and_drop_distance_heading_and_center(self):
        sensor = StereoEntry(CAMERA)
        for rise in (-.15, .15):
            with self.subTest(rise=rise):
                obs, _ = sensor.observe(render_flight(sensor, rise=rise), np.array([1., 0., 0., 0.]))
                self.assertIsNotNone(obs)
                self.assertAlmostEqual(obs.x*np.cos(.09), .73, delta=.045)
                self.assertAlmostEqual(np.arctan(obs.slope), .09, delta=.07)
                self.assertAlmostEqual(obs.center, -.04, delta=.045)
                self.assertAlmostEqual(obs.rise, rise, delta=.007)

    def test_missing_either_side_has_no_center_and_full_dropout_cannot_prove_clear(self):
        sensor = StereoEntry(CAMERA)
        d = render_flight(sensor, rise=.10)
        d[:, :22] = np.nan
        obs, _ = sensor.observe(d, np.array([1., 0., 0., 0.]))
        self.assertIsNotNone(obs)
        self.assertIsNone(obs.center)
        self.assertEqual(sensor.observe(np.full_like(d, np.nan), np.array([1., 0., 0., 0.])), (None, False))


class GateTest(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[1., 0., 0., 0.]])
        self.g = np.array([[0., 0., -1.]])
        self.w = np.zeros((1, 3))
        self.v = np.array([[.403, 0., 0.]])
        self.f = np.array([[[0., .10, -.81, 1., 0., 0., 0.],
                            [0., -.10, -.81, 1., 0., 0., 0.]]])
        self.gate = StairEntryReadiness(1, CAMERA)

    def step(self, tick, e, *, allow=True, feet=None):
        self.gate.frame_tick = tick
        self.gate.valid_frame[:] = True
        self.gate.edge[0] = e
        return self.gate.command(tick, self.v if allow else self.v*0.,
                                 self.g, self.w, self.f if feet is None else feet)[0]

    def test_must_retain_a_measured_center_and_stable_feet_across_decisions(self):
        near = Edge(.55, 0., 0., .10, -.74)
        self.step(0, near, allow=False)
        for k in (10, 20):
            self.assertEqual(self.step(k, near)[0], 0.)
        self.assertEqual(self.step(30, Edge(.55, 0., None, .10, -.74))[0], 0.)
        for k in (40, 50):
            self.assertEqual(self.step(k, near)[0], 0.)
        self.assertAlmostEqual(self.step(60, near)[0], self.v[0, 0], places=6)
        self.assertEqual(self.gate.phase, ["step"])
        self.assertEqual(self.step(70, near, allow=False)[0], 0.)
        # Stale depth during a swing suppresses forward even if the last edge was adequate.
        self.assertEqual(self.gate.command(80, self.v, self.g, self.w, self.f)[0, 0], self.v.astype("f")[0,0])
        self.gate.frame_tick = 60
        self.assertEqual(self.gate.command(90, self.v, self.g, self.w, self.f)[0, 0], 0.)

    def test_align_cannot_release_distant_edge_or_only_side_witnesses(self):
        self.step(0, Edge(.55, .23, -.19, .10, -.74))
        for tick in (10, 20, 30, 40):
            cmd = self.step(tick, Edge(.94, .0, .0, .10, -.74))
            self.assertEqual(cmd[0], 0.)
        cmd = self.step(50, Edge(.55, .23, -.19, .10, -.74))
        self.assertEqual(cmd[0], 0.)
        self.assertLess(cmd[1], 0.)
        self.assertLess(cmd[2], 0.)

    def test_upward_toe_and_downward_heel_checks(self):
        for rise, x, reason in ((.10, .01, "low_toe_at_lip"), (-.10, .20, "low_heel_at_departure_lip")):
            with self.subTest(rise=rise):
                self.gate = StairEntryReadiness(1, CAMERA)
                self.gate.phase[0] = "step"
                self.gate.anchor[0] = [.16, -.84+rise, rise, 0.]
                self.gate.swing[0] = 0
                feet = self.f.copy()
                feet[0, 0, 0] = x
                out = self.step(0, None, feet=feet)
                self.assertEqual(out[0], 0.)
                self.assertEqual(self.gate.last[0]["reason"], reason)

    def test_occluded_lane_never_uses_other_lanes_exposure(self):
        gate = StairEntryReadiness(2, CAMERA)
        frame = render_flight(gate.stereo, rise=.10, edge=.90)
        gate.capture(0, np.stack([np.full_like(frame, np.nan), frame]), np.repeat(self.q, 2, axis=0))
        inputs = [np.repeat(v, 2, axis=0) for v in (self.v, self.g, self.w, self.f)]
        output = gate.command(0, *inputs)
        self.assertEqual(output[0, 0], 0.)
        self.assertGreater(output[1, 0], 0.)
        self.assertTrue(np.array_equal(output, gate.command(0, *inputs)))


if __name__ == "__main__":
    unittest.main()
