# Author: Codex (IIC)
"""Exercise the stair dispatch without loading a robot SDK or a physics engine."""
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from g1_teleop import __main__ as cli
from simulation.teleop import b0_stairs as stairs


class StairMode(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.backend.run.return_value = 0
        for ctx in (
                patch.dict(os.environ, G1_TELEOP_TARGET="mujoco"),
                patch.dict(sys.modules, b0_stairs=self.backend),
                patch.object(cli, 'live_session_lock', side_effect=AssertionError('live lock')),
                patch.object(cli, 'connect', side_effect=AssertionError('SDK connection')),
                patch.object(sys.stdin, 'isatty', return_value=True),
                patch.object(sys.stdout, 'isatty', return_value=True)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def rejected(self, args):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as status:
            cli.main(args)
        self.assertEqual(status.exception.code, 2)
        self.backend.run.assert_not_called()

    def test_default_robot_target_fails_closed(self):
        del os.environ['G1_TELEOP_TARGET']
        for direction in ('up', 'down'):
            self.rejected(['--stairs', direction])

    def test_no_mixed_modes_or_standalone_index(self):
        self.rejected(['--stair-start', '5'])
        self.rejected(['--stairs', 'other'])
        for flags in (['--status'], ['--preview'], ['--live'], ['--feedback'], ['--dry-run'],
                      ['--stair-start', '0'], ['--stair-start', '101'], ['--timed-velocity'],
                      ['--straight-speed', '0.5'], ['--run-fsm', '802'], ['--interface', 'eth0']):
            self.rejected(['--stairs', 'up', *flags])

    def test_both_directions_dispatch_before_sdk(self):
        for direction, index in [('up', 1), ('down', 100)]:
            args = ['--stairs', direction]
            if index != 1:
                args += ['--stair-start', str(index)]
            self.assertEqual(cli.main(args), 0)
            self.assertEqual(self.backend.run.call_args.args[:2], (direction, index))

    def test_fault_never_falls_back_to_live(self):
        self.backend.run.side_effect = RuntimeError("bad model")
        with redirect_stderr(StringIO()):
            self.assertEqual(cli.main(['--stairs', 'down']), 1)

    def test_warmup_motion_does_not_start_a_trial_or_mask_stop(self):
        keys = Mock()
        keys.read_from.side_effect = ['i', 'k']
        session = stairs.Keyboard(0, keys)
        session.last_level = 0
        with patch.object(stairs.select, 'select', return_value=([0], [], [])):
            with self.assertRaises(stairs.Stopped):
                session.wait(50, 0)
        self.assertIsNone(session.deadline)

    def test_wrong_weights_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            actor = root / stairs.MODEL / 'exported/actor.onnx'
            actor.parent.mkdir(parents=True)
            actor.write_bytes(b'other')
            with self.assertRaisesRegex(RuntimeError, 'actor.onnx'):
                stairs.check_assets(root)

    def test_input_expiry_stop_and_unrecognized_keys(self):
        keys = cli.TerminalKeys()
        for data in [b'k', b' ', b'ik', b',', b'8', b'\x04', b'\x1b[B', b'\x03']:
            session = stairs.Keyboard(0, keys)
            session.accept(keys.read(b'\x1b[A'), 1.)
            self.assertEqual(session.deadline, 2.)
            with self.assertRaises(stairs.Stopped):
                session.accept(keys.read(data, 'i'), 1.1)
        session = stairs.Keyboard(0, keys)
        session.accept('i', 2.)
        session.accept('i', 2.75)
        with self.assertRaises(stairs.Stopped):
            session.accept('i', 3.75)
        session.stop()
        with self.assertRaises(stairs.Stopped):
            session.wait(0, 0)


if __name__ == '__main__':
    unittest.main()
