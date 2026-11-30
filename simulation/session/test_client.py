# Author: Codex (IIC)
"""Exercise the simulator SDK on a real Unix socket and the terminal command grammar."""

import json
import os
import socketserver
import tempfile
import threading
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, call, patch

from simulation.session.client import SimClient, SimError, socket_path
from simulation.session.shell import execute, teleop


class TestClient(unittest.TestCase):
    def test_attach_leaves_fsm_and_clock_unchanged_until_operator_sends_keys(self):
        from g1_teleop.__main__ import TerminalKeys

        client = Mock()
        client.status.return_value = {"mode": "scene", "paused": True, "fsm_id": 502,
                                      "default_fsm_id": 502, "run_fsm_id": 802}
        client.key.return_value = {"moving_key": None, "deadline": None, "message": "모의 입력"}
        sequence = iter((b"8", b"\r", b"b", b"\r", b"\x04"))

        def read_from(keys, fd, moving_key, deadline):
            return keys.read(next(sequence), moving_key)

        with patch("sys.stdin.isatty", return_value=True), patch("sys.stdin.fileno", return_value=0), \
                patch("g1_teleop.__main__.keyboard_terminal", return_value=nullcontext()), \
                patch.object(TerminalKeys, "read_from", read_from), \
                patch("select.select", return_value=([0], [], [])), redirect_stdout(StringIO()) as output:
            teleop(client)
        self.assertEqual(client.mock_calls, [call.status(), call.key("8"), call.key("\r"),
                                             call.key("b"), call.key("\r"), call.key("k")])
        self.assertEqual(TerminalKeys().read(b"b"), "\x1b")
        self.assertIn("현재 모의 FSM=502", output.getvalue())
        self.assertIn("기본 FSM=502", output.getvalue())

    def test_fsm_command_reads_current_state_without_changing_it(self):
        client = Mock()
        client.status.return_value = {"fsm_id": 501, "default_fsm_id": 502}
        self.assertEqual(execute(client, ["fsm"]), "현재 모의 FSM=501 · 기본 FSM=502")
        self.assertEqual(client.mock_calls, [call.status()])
        with self.assertRaises(ValueError):
            execute(client, ["fsm", "500"])

    def test_wire_format_errors_and_reconnect_after_failure(self):
        received = []

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                packet = json.loads(self.rfile.readline())
                received.append(packet)
                if packet["command"] == "pause":
                    self.wfile.write(b'{"ok":false,"error":"unavailable"}\n')
                elif packet["command"] == "resume":
                    self.wfile.write(b'{"ok":true,"result":1}')
                else:
                    self.wfile.write(b'{"ok":true,"result":')
                    self.wfile.write(b'{"accepted":true}}\n')

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.sock"
            with socketserver.UnixStreamServer(str(path), Handler) as server:
                thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
                thread.start()
                try:
                    with patch.dict(os.environ, {"G1_SIM_SOCKET": str(path)}):
                        client = SimClient()
                        self.assertEqual(socket_path(), client.path)
                    self.assertEqual(client.terrain("stairs", steps=3, step_height=.18), {"accepted": True})
                    with self.assertRaisesRegex(SimError, "unavailable"):
                        client.pause()
                    with self.assertRaises(SimError):
                        client.resume()
                    self.assertEqual(client.move(.2), {"accepted": True})
                    self.assertEqual(received, [{"command": "terrain", "terrain": "stairs", "steps": 3,
                                                 "step_height": .18}, {"command": "pause"}, {"command": "resume"},
                                                {"command": "move", "vx": .2, "vy": 0., "yaw": 0.}])
                finally:
                    server.shutdown()
                    thread.join()

    def test_console_terrain_presets_and_numbers(self):
        client = Mock()
        client.terrain.return_value = {"mode": "scene", "terrain": "ramp", "course": {"angle_deg": 12},
                                       "paused": True, "sim_time_s": 0}
        self.assertIn("경사로 12°", execute(client, ["terrain", "ramp", "12"]))
        client.terrain.assert_called_with("ramp", slope_deg=12.)
        execute(client, ["terrain", "stairs", "4", ".15", ".35"])
        client.terrain.assert_called_with("stairs", steps=4, step_height=.15, step_depth=.35)
        execute(client, ["terrain", "stairs"])
        client.terrain.assert_called_with("stairs")
        for words in (["terrain", "stairs", "2.4", ".1", ".2"], ["move", "nan"], ["pause", "extra"]):
            with self.subTest(words=words), self.assertRaises(ValueError):
                execute(client, words)
        self.assertIsNone(execute(client, ["exit"]))
        client.move.assert_not_called()


if __name__ == "__main__":
    unittest.main()
