# Author: Codex (IIC)
"""Check the vertical risers of real, enabled Isaac stair collision cubes."""
from importlib.util import find_spec
from itertools import product
import os
from unittest.mock import patch
import subprocess
import sys
import unittest


def check_risers_in_kit():
    from isaaclab.app import AppLauncher

    # USD collider readback also works headlessly with CUDA explicitly hidden.
    device = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else "cuda:0"
    app = AppLauncher(headless=True, enable_cameras=device != "cpu", device=device).app
    import isaaclab.sim as sim_utils
    from simulation.isaaclab.stair_course import Course, KINDS, TRAIN_GOINGS_M
    from simulation.isaaclab.stair_env import spawn_course
    from simulation.isaaclab.stair_sequential import panel
    from simulation.isaaclab.stair_verification import checked_lane_geometry

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.002, device=device))
    assert sim is not None
    check = unittest.TestCase()
    for index, (kind, going) in enumerate(product(KINDS, (TRAIN_GOINGS_M[0], TRAIN_GOINGS_M[-1]))):
        course = Course(kind, .20, going_m=going)
        spawn_course(index, course)
        measured = course.collider_geometry
        for key, flight in [("ascent_rises_m", course.up_treads), ("descent_drops_m", course.down_treads)]:
            check.assertEqual(len(measured[key]), len(flight))
            for height in measured[key]:
                check.assertAlmostEqual(height, .20, places=5)
        trial = dict(id="riser-readback", course=kind, rise_mm=200, going_m=going, approach_m=.85,
                     reset_delta=dict(x_m=0., y_m=0., yaw_rad=0.))
        lane = dict(course_geometry=course.metadata(), behavior_provenance=dict(baseline_torso_xy_yaw=[0., 0., 0.]),
                    initial_state=dict(torso_pose=[0., 0., 0., 1., 0., 0., 0.]))
        checked_lane_geometry(lane, trial)
        flight = "ascent_rises_m" if course.up_treads else "descent_drops_m"
        measured[flight][0] = .15
        with check.assertRaisesRegex(ValueError, flight):
            checked_lane_geometry(lane, trial)
    # A geometry-generation mistake can agree with its own authored boxes.
    # The independent difference between consecutive physical tops must still fail.
    broken = Course("up", .20, going_m=.25)
    box = next(box for box in broken.boxes if box["name"] == broken.up_treads[0])
    box["pos"][2] -= .01
    with check.assertRaisesRegex(RuntimeError, "Physical riser heights"):
        spawn_course(6, broken)
    with patch.dict(os.environ, G1_STAIR_LANE_LAYOUT="compact-yz-v1"):
        for index, course in enumerate(panel(1, 2), 7):
            spawn_course(index, course)
            measured = course.collider_geometry
            check.assertEqual(measured["tread_count"], 4)
            rises = measured["ascent_rises_m"] if course.kind == "up" else measured["descent_drops_m"]
            check.assertEqual(len(rises), 4)
            for rise in rises:
                check.assertAlmostEqual(rise, .17, places=5)
            for field in ("tread_depth_range_m", "adjacent_edge_spacing_range_m"):
                for depth in measured[field]:
                    check.assertAlmostEqual(depth, .33, places=5)
    print("USD_RISER_CHECK_PASSED", flush=True)
    app.close()


class RiserTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("isaaclab"), "requires the Isaac Lab environment")
    def test_risers_and_treads_in_enabled_usd_colliders(self):
        result = subprocess.run([sys.executable, "-m", "simulation.isaaclab.test_stair_riser", "--check"],
                                capture_output=True, text=True, timeout=150)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        # Kit shutdown can consume the nonzero Python exit code on failure.
        self.assertIn("USD_RISER_CHECK_PASSED", result.stdout, (result.stdout + result.stderr)[-4000:])


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check_risers_in_kit()
    else:
        unittest.main()
