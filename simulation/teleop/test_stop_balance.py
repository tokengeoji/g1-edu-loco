# Author: Codex (IIC)
"""No physics, robot or SDK required."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest

import numpy as np

from g1_teleop.__main__ import TerminalKeys
from simulation.teleop.b0_stairs import StopKeyboard, Stopped
from simulation.teleop.entry_report import stopped_report
from simulation.teleop.stop_balance import (
    ankle_torque, damp_retraction, equivalent_rest_target, pace_target, received_target, rest_gains,
    stopped, verify_effort, verify_rest,
)


class ManualStop(unittest.TestCase):
    def test_equivalent_rest_torque(self):
        kp, kd = rest_gains()
        q = np.linspace(-.52, .27, 29)
        dq = np.linspace(.28, -.17, 29)
        tau = np.sin(np.arange(29))*12.
        target = equivalent_rest_target(q, dq, tau)
        np.testing.assert_allclose(kp*(target-q)-kd*dq, tau, atol=1.e-12)
        np.testing.assert_array_equal(equivalent_rest_target(q, dq*0, tau*0), q)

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

    def test_stop_in_buffered_keys_ends_trial_before_confirmation(self):
        self.entry.ready = True
        # The shared key reader converts a stop mixed with other keys to space.
        with self.assertRaises(Stopped):
            self.op.accept(self.keys.read(b"s\ri"), 2.)
        self.assertFalse(self.op.armed)
        self.assertFalse(self.op.go)

    def test_lost_support_cannot_start(self):
        self.entry.ready = True
        self.op.accept("\n", 2.1)
        self.assertTrue(self.op.armed)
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
            expect[11+j] = -.085
            np.testing.assert_array_equal(damp_retraction(v,q,dq), expect)
            q[12-j] = .39
            q[24-j] = .40
            np.testing.assert_allclose(damp_retraction(v,q,dq), .5*expect)
            q[12-j] = .48
            np.testing.assert_array_equal(damp_retraction(v,q,dq), v)
            q[12-j] = 0.
            q[23+j] = .7
            np.testing.assert_array_equal(damp_retraction(v,q,dq), v)
            self.assertFalse(v.any())


class StopReport(unittest.TestCase):
    def setUp(self):
        self.good = dict(variant='settled', panel=5, speed=.5, delay=False, jitter=False,
                         direction='UP', index=1, seed=4, initial_m=.75, y=.01, ordinary=True,
                         safe=True, level=10, strict_level=10, sequence='LR'*5, reason='safe',
                         phase='stairs', flat_ok=True, advance=1., continuous=True, switch_m=.5,
                         min_load=.35, speed_norm=.02, omega_norm=.06, stable_ticks=180,
                         event_tick=80, hold_tick=94, switch_tick=150, dwell=180,
                         event_m=.62, end_m=-4., time_s=12.,
                         verified_rest_ticks=180, rest_load_min=.35, rest_speed_max=.03,
                         rest_spin_max=.08, rest_joint_speed_max=.30)
        self.down = dict(self.good, direction='DOWN')

    def test_blocked_entry_stays_in_denominator(self):
        refused = {k:self.good[k] for k in ('variant','panel','speed','delay','jitter','direction',
                                             'index','seed','initial_m','y')}
        refused.update(ordinary=False, safe=False, level=0, reason='approach_timeout', phase='flat')
        m = stopped_report([refused,self.down], count=1)[0]['UP']
        self.assertEqual((m['n'],m['switches'],m['failures_before_stairs'],m['safe']), (1,0,1,0))

    def test_reject_partial_repeated_or_tampered_pairs(self):
        pair = [self.good,self.down]
        result = stopped_report(pair, count=1)[0]['DOWN']
        self.assertEqual(result['safe'], 1)
        self.assertEqual(result['mean_vx_after_switch_safe_mps_min_median_max'], [.5]*3)
        for bad in ([self.good],pair+pair,pair+[dict(r,panel=6) for r in pair],
                    pair+[dict(r,variant='balanced',hold_tick=95) for r in pair]):
            with self.assertRaises(ValueError):
                stopped_report(bad, count=1)
        for change in (dict(safe=False),dict(seed=8),dict(switch_m=.56),dict(advance=.999),
                       dict(sequence='X'*10),dict(rest_speed_max=.031),dict(strict_level=9)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                stopped_report([self.good,dict(self.down,**change)], count=1)

    def test_control_and_guard_provenance(self):
        common = dict(evaluation_sha256="a"*64, brake_ticks=3, brake_max_nm=10.,
                      torque_error_nm=1.e-12)
        up, down = [dict(row, **common) for row in (self.good, self.down)]
        report = stopped_report([up,down],count=1)[0]
        self.assertEqual(report["UP"]["motor_torque_checks"], 1)
        for changes in (dict(evaluation_sha256="b"*64), dict(torque_error_nm=2.e-8),
                        dict(brake_max_nm=float("nan")),dict(brake_max_nm=15.1),dict(brake_ticks=-1),
                        dict(trip_tick=2),dict(stamped=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                stopped_report([up,dict(down,**changes)], count=1)

    def test_projection_audit_stays_separate_from_measured_limits(self):
        pair = [dict(r,variant="u346_limit",limited_cycles=3,max_projection_rad=.1)
                for r in (self.good,self.down)]
        stats = stopped_report(pair,count=1)[0]["UP"]
        self.assertEqual(stats["safe"], 1)
        self.assertEqual(stats["max_projection_rad_min_median_max"], [.1]*3)
        for change in (dict(limited_cycles=-1),dict(max_projection_rad=float("nan")),
                       dict(limited_cycles=0),dict(max_projection_rad=0.)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                stopped_report([dict(pair[0],**change),pair[1]], count=1)

    def test_history_probes_remain_separate(self):
        pair = [dict(r, variant="settled", probe="depth60", depth_hz=60, image_age_ms={"20":2})
                for r in (self.good, self.down)]
        stress = [dict(r, prior_goal="load10", load_scale=1.1) for r in pair]
        report = stopped_report(pair+stress, count=1)
        self.assertEqual({r.get("prior_goal", "target") for r in report}, {"target", "load10"})
        with self.assertRaises(ValueError):
            stopped_report([stress[0],dict(stress[1],load_scale=.9)], count=1)

    def test_camera_ages_do_not_merge_with_nominal_depth(self):
        pair = [dict(r,probe="depth60",depth_hz=60,image_age_ms={"20":2,"25":1,"30":2})
                for r in (self.good,self.down)]
        reports = stopped_report([self.good,self.down]+pair,count=1)
        self.assertEqual(len(reports), 2)
        result = next(r for r in reports if r["probe"]=="depth60")
        self.assertEqual(result["DOWN"]["image_age_ms"], {20:2,25:1,30:2})
        for change in (dict(depth_hz=50),dict(image_age_ms={"15":1}),
                       dict(image_age_ms={}),dict(image_age_ms={"25":-1})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                stopped_report([pair[0],dict(pair[1],**change)], count=1)


class AnkleBrake(unittest.TestCase):
    def test_pacing_uses_the_same_rule_for_both_legs(self):
        zero = np.zeros(29)
        expected = zero.copy()
        expected[11:13] = .012
        expected[23:25] = .009
        for speed,sign in ((.45,-1),(.50,0),(.55,1)):
            np.testing.assert_allclose(pace_target(zero,speed,.71,-1.,1.),sign*expected)
            np.testing.assert_array_equal(pace_target(zero,speed,.49,-1.,1.),zero)
        self.assertFalse(zero.any())
        with self.assertRaises(ValueError):
            pace_target(zero,.45,np.nan,-1.,1.)

    def test_opposes_only_approaching_motion_and_saturates(self):
        lo = np.array([-.87,-.87,-.26,-.26])
        hi = np.array([.52,.52,.26,.26])
        q = np.array([-.83,.48,-.23,.23])
        dq = np.array([-5.,5.,-1.,1.])
        torque = ankle_torque(q,dq,lo,hi)
        self.assertTrue(np.all(torque*dq < 0.))
        self.assertEqual(list(torque[:2]), [15.,-15.])
        np.testing.assert_allclose(torque[2], -torque[3])
        np.testing.assert_array_equal(ankle_torque(q,-dq,lo,hi), np.zeros(4))
        np.testing.assert_array_equal(ankle_torque(q,dq/100,lo,hi), np.zeros(4))
        np.testing.assert_array_equal(ankle_torque(hi,np.zeros(4),lo,hi), np.zeros(4))

    def test_replays_braking_and_first_delayed_command(self):
        # Two physics ticks use the outgoing gains until the first stair command.
        robot = SimpleNamespace(kp=np.full(29,30.),kd=np.full(29,2.),
                                ctrl_lower=np.full(29,-50.),ctrl_upper=np.full(29,50.))
        hold = SimpleNamespace(kp=np.full(29,40.),kd=np.full(29,3.))
        e = SimpleNamespace(r=robot, switch=1, variant='settled', hold=hold, applied=np.zeros(29), stamped=False)
        z = dict(state=np.zeros((9,87)), bounds=np.zeros((6,29)), control=np.zeros((3,65)))
        z['bounds'][2:4] = [[-1.],[1.]]
        z['control'][1:,32] = .2
        z['state'][3:8,25] = .98
        z['state'][3:8,54] = 4.
        z['state'][4:6,83] = -50.  # Held target, saturated.
        z['state'][6:,83] = 30.*(.2-.98)-2.*4.-15.
        row = dict(control_delay_ticks=[0,2,0])
        stats = verify_effort(z,row,e)
        self.assertAlmostEqual(stats['brake_max_nm'], 15., places=12)
        self.assertEqual(stats['brake_ticks'], 3)
        z['state'][6,83] += 1.e-4
        with self.assertRaises(ValueError):
            verify_effort(z,row,e)

    def test_arrival_feedback_is_bounded(self):
        target = np.array([.2,-.2,.1])
        prev = np.array([.1,-.1,-.5])
        self.assertIs(received_target(target,prev,0.,-.4,.4),target)
        self.assertIs(received_target(target,None,.02,-.4,.4),target)
        np.testing.assert_allclose(received_target(target,prev,.01,-.4,.4), [.2625,-.2625,.4])
        with self.assertRaises(ValueError):
            received_target(target,prev,.021,-.4,.4)
        for age in (-.001, float("nan"), float("inf")):
            with self.subTest(age=age), self.assertRaises(ValueError):
                received_target(target,prev,age,-.4,.4)
