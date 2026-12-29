# Author: Codex (IIC)
"""No physics, robot or SDK required."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest

import numpy as np

from g1_teleop.__main__ import TerminalKeys
from simulation.teleop.b0_stairs import StopKeyboard, Stopped
from simulation.teleop.stop_balance import damp_retraction, stopped, verify_rest


class ManualStop(unittest.TestCase):
    def setUp(self):
        self.output = redirect_stdout(StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.entry = SimpleNamespace(ready=False)
        self.keys = TerminalKeys()
        self.op = StopKeyboard(0, self.keys, self.entry)
        self.op.accept("i", 1.)
        self.op.accept(self.keys.read(b"s"), 1.1)

    def test_explicit_confirmation_and_fresh_forward(self):
        self.assertTrue(self.op.brake)
        self.assertIsNone(self.op.deadline)
        self.op.accept("\r", 1.2)
        self.op.accept("i", 1.3)
        self.assertFalse(self.op.go)
        self.entry.ready = True
        self.op.accept("i", 1.4)
        self.assertFalse(self.op.go)
        self.op.accept("\r", 1.5)
        self.assertTrue(self.op.armed)
        self.assertFalse(self.op.go)
        self.op.accept("i", 1.6)
        self.assertTrue(self.op.go)
        with self.assertRaises(Stopped):
            self.op.accept("i", 2.6)

    def test_burst_or_lost_support_cannot_start(self):
        self.entry.ready = True
        self.op.accept(self.keys.read(b"s\ri"), 2.)
        self.assertFalse(self.op.armed)
        self.op.accept("\n", 2.1)
        self.entry.ready = False
        self.op.accept("i", 2.2)
        self.assertFalse(self.op.go)
        with self.assertRaises(Stopped):
            self.op.accept("k", 2.3)

    def test_no_change_to_other_keyboard_instances(self):
        self.assertNotIn(b"s", TerminalKeys.commands)
        self.assertEqual(self.keys.read(b"\x1b[A"), "i")


class RestCheck(unittest.TestCase):
    def setUp(self):
        # Tick 240 (zero based) through 419, with forward input at policy tick 105.
        n = 424
        c = np.zeros((360,15))
        c[:,0] = np.repeat(np.arange(241,421), 2)
        c[:,1] = np.tile([1,2], 180)
        c[:,2:5] = [0,50,1]
        c[:,10] = 50.
        self.row = dict(hz=200, steps=n, di='UP', seed=49, weight_n=100.)
        self.z = dict(root=np.zeros((n,13)), state=np.zeros((n,87)), control=np.zeros((106,65)),
                      geom_names=np.array(['iic_start_flat','iic_tread_1']),
                      body_names=np.array(['world','left_ankle_roll_link','right_ankle_roll_link']),
                      contact_extra=c)
        self.z['root'][:,0] = .50

    def verify(self):
        return verify_rest(self.z, 105, 59, 180, self.row)

    def test_exact_rest_window(self):
        self.assertTrue(stopped(np.zeros(3),np.zeros(3),np.zeros(29),np.array([.35,.65])))
        self.assertEqual(self.verify()['verified_rest_ticks'], 180)
        self.z['root'][420,7] = .7
        self.z['root'][239,7] = .7
        self.verify()
        for key, i, j, value in [('root',240,7,.031),('root',419,11,.081),('state',327,57,-.301),
                                 ('root',419,0,.551),('control',100,1,.10),('contact_extra',1,10,34.9),
                                 ('contact_extra',359,2,1.),('contact_extra',4,4,.01)]:
            with self.subTest(key=key,tick=i,axis=j):
                a = self.z[key]
                old = a[i,j]
                a[i,j] = value
                with self.assertRaises(ValueError):
                    self.verify()
                a[i,j] = old

    def test_delay_sequence(self):
        self.row['control_delay_ticks'] = [0]*105+[int(np.random.default_rng(49+4309).integers(5))]
        self.verify()
        self.row['control_delay_ticks'][41] = 2
        with self.assertRaises(ValueError):
            self.verify()

    def test_retraction_is_symmetric_and_bounded(self):
        v = np.zeros(29)
        for j in (0,1):
            q = np.zeros(29)
            dq = np.zeros(29)
            q[25+j], q[26-j] = .3, -.7
            dq[11+j] = 4.
            expect = v.copy()
            expect[11+j] = -.06
            np.testing.assert_array_equal(damp_retraction(v,q,dq), expect)
            q[23+j] = .7
            np.testing.assert_array_equal(damp_retraction(v,q,dq), v)
            self.assertFalse(v.any())
