# Author: Codex (IIC)
"""Check that simulator values, recorded temperatures and manual inputs stay distinguishable."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from simulation.monitoring.health import format_health, main


class TestHealth(unittest.TestCase):
    def test_simulation_reports_joint_activity_and_sensor_availability(self):
        sample = {"joints": [{"name": "left_knee", "dq_rad_s": -2, "sim_actuator_torque_nm": 4.5}],
                  "sim_time_s": 1.25}
        text = format_health(sample, "mujoco")
        self.assertIn("모의 t=1.250 s", text)
        self.assertIn("2.000 rad/s (left_knee)", text)
        self.assertIn("4.500 N·m (left_knee)", text)
        self.assertIn("온도 / BMS / 전압 미제공", text)

    def test_manual_alarm_boundaries_and_invalid_inputs(self):
        for values, level in [(("40", "70"), "WARN"), (("5", "40"), "COLD-DANGER"),
                              (("40", "10"), "COLD-WARN"), (("5", "80"), "DANGER")]:
            with self.subTest(values=values), redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(main(["--check-temperature", *values]), 0)
                self.assertIn("수동 시험 입력", stream.getvalue())
                self.assertTrue(stream.getvalue().rstrip().endswith("온도 경보 " + level))
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--check-temperature", value, "40"])

    def test_pc2_replay_emits_each_temperature_update_and_rejects_other_sources(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "state"
            path.mkdir()
            manifest = path / "manifest.json"
            manifest.write_text(json.dumps({"source": "unitree", "complete": True}))
            joint = {"index": 0, "name": "test_joint", "temperature_casing_c": None,
                     "temperature_winding_c": 80}
            samples = [{"temperature_host_rx_monotonic_ns": stamp, "host_rx_monotonic_ns": rx,
                        "joints": [joint], "imu": {"temperature_c": None}}
                       for stamp, rx in ((0, 0), (0, 1000), (10_000_000_000, 10_000_000_100))]
            (path / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
            with redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(main(["--replay", root]), 0)
                self.assertEqual(stream.getvalue().count("PC2 실측 기록"), 2)
                self.assertIn("test_joint\t—\t80\tDANGER (부분 측정)", stream.getvalue())
                self.assertIn("IMU 온도 미제공", stream.getvalue())
            manifest.write_text(json.dumps({"source": "synthetic", "complete": True}))
            with redirect_stderr(io.StringIO()) as stream:
                self.assertEqual(main(["--replay", root]), 1)
                self.assertIn("requires a completed Unitree", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
