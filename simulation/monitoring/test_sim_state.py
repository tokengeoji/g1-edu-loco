# Author: Codex (IIC)
"""Check simulation logging with joint addresses that differ from actuator order."""

import json
import tempfile
import unittest
from pathlib import Path

import mujoco

from g1stairs.monitoring.dashboard import Recording
from simulation.monitoring.__main__ import Latest
from simulation.monitoring.sim_state import SimStateRecorder


class TestSimState(unittest.TestCase):
    def test_live_and_recorded_samples_preserve_dynamics_and_missing_sensors(self):
        model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody><body><freejoint/><geom size=".1"/>
            <body><joint name="a"/><geom size=".1"/>
              <body><joint name="b"/><geom size=".1"/></body>
            </body>
          </body></worldbody>
          <actuator><motor joint="b"/><motor joint="a"/></actuator>
        </mujoco>""")
        data = mujoco.MjData(model)
        data.qpos[-2:] = [.10, .25]
        data.qvel[-2:] = [.50, .75]
        data.ctrl[:] = [1.0, 2.0]
        mujoco.mj_forward(model, data)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            live = Latest(path)
            self.assertEqual(live.sample()["status"], "waiting")
            log = SimStateRecorder(model, path)
            try:
                log.sample(data)
                log.sample(data)
                sample = live.sample()["sample"]
                self.assertEqual(sample["joints"][0]["name"], "b")
                self.assertEqual(sample["joints"][0]["q_rad"], .25)
                self.assertEqual(sample["joints"][0]["dq_rad_s"], .75)
                self.assertEqual(sample["joints"][0]["sim_actuator_torque_nm"], 1.)
                self.assertIsNone(sample["joints"][0]["temperature_casing_c"])
                self.assertIsNone(sample["joints"][0]["temperature_winding_c"])
                self.assertIsNone(sample["imu"]["temperature_c"])
                self.assertIsNone(sample["bms"])
                self.assertIsNone(sample["motor_bus_voltage_v"])
                for _ in range(50):
                    mujoco.mj_step(model, data)
                log.sample(data)
            finally:
                log.close()
            self.assertEqual(live.sample()["status"], "finished")
            replay = Recording(path / "state").sample(1)
            self.assertEqual(replay["sample_count"], 2)
            self.assertEqual(replay["source"], "mujoco")
            self.assertAlmostEqual(replay["sample"]["sim_time_s"], .1)
            self.assertEqual(replay["sample"], live.sample()["sample"])
            with self.assertRaises(FileExistsError):
                SimStateRecorder(model, path)

    def test_live_read_waits_for_complete_jsonl_line(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            state = path / "state"
            state.mkdir()
            (state / "manifest.json").write_text(json.dumps({"source": "mujoco", "complete": False}))
            live = Latest(path)
            with (state / "samples.jsonl").open("wb") as stream:
                stream.write(b'{"i":0}\n{"i"')
                stream.flush()
                self.assertEqual(live.sample()["sample"], {"i": 0})
                stream.write(b':1}\n')
                stream.flush()
                self.assertEqual(live.sample()["sample"], {"i": 1})


if __name__ == "__main__":
    unittest.main()
