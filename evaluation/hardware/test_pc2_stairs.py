# Author: Codex (IIC)
"""Offline only. Use deterministic clocks, sensor messages and policy outputs."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from evaluation.hardware import pc2_fetch as fetcher, pc2_stairs as pc, stair_status, stair_worker
from evaluation.hardware.b0_replay import cuda_graph
from evaluation.hardware.stair_worker import Link, UserOutput


class CudaWarmup(unittest.TestCase):
    def test_requires_cuda_compute_and_matching_output(self):
        cuda, cpu = "CUDAExecutionProvider", "CPUExecutionProvider"
        settings = NS()
        result = np.zeros((1, 29), np.float32)
        names, op, reference = [cuda, cpu], "Gemm", result

        def profile():
            filename = Path(settings.profile_file_prefix + ".json")
            filename.write_text(json.dumps([dict(cat="Node", args=dict(provider=cuda, op_name=op))]))
            return filename

        gpu = NS(disable_fallback=lambda: None, get_providers=lambda: names,
                 get_inputs=lambda: [NS(name="obs", type="tensor(float)", shape=[1, 896])],
                 run=lambda *_: [result], end_profiling=profile)
        ort = NS(get_available_providers=lambda: [cuda, cpu], SessionOptions=lambda: settings,
                 InferenceSession=lambda *a, providers: gpu if providers[0] != cpu else NS(run=lambda *_: [reference]))
        self.assertIs(cuda_graph(ort, b"model", "actor"), gpu)
        op = "Mul"
        gpu.get_inputs = lambda: [NS(name="mean", type="tensor(float)", shape=["batch", 29]),
                                  NS(name="joint", type="tensor(double)", shape=["batch", 29]),
                                  NS(name="context", type="tensor(double)", shape=["batch", 4])]
        self.assertIs(cuda_graph(ort, b"model", "feedback.onnx"), gpu)
        op = "Gemm"
        reference = result + 1
        with self.assertRaisesRegex(RuntimeError, "불일치"):
            cuda_graph(ort, b"model", "actor")
        op = "MemcpyToHost"
        with self.assertRaisesRegex(RuntimeError, "연산 실행 미확인"):
            cuda_graph(ort, b"model", "actor")
        names = [cpu]
        with self.assertRaisesRegex(RuntimeError, "초기화 실패"):
            cuda_graph(ort, b"model", "actor")
        ort.get_available_providers = lambda: [cpu]
        with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider 없음"):
            cuda_graph(ort, b"model", "actor")


class Model:
    normalize = staticmethod(pc.normalized)

    def __init__(self):
        self.sdk = np.arange(29)[::-1]
        self.names = [str(i) for i in range(29)]
        self.lower, self.upper = -np.ones(29), np.ones(29)
        self.upper[27] = .2618
        self.urdf = np.column_stack((self.lower, self.upper))
        self.speed, self.effort = np.full(29, 10.), np.full(29, 30.)
        self.kp, self.kd = np.full(29, 100.), np.ones(29)
        self.neutral, self.sign = np.zeros(29), np.ones(29)
        self.history = [[]]
        self.calls = []
        self.scale = np.ones(29)
        self.actor_mean = np.zeros(29)
        self.target = np.zeros(29)

    def step(self, q, dq, quat, gyro, image, first, speed, age, previous_goal):
        self.calls.append((speed, age, previous_goal is not None))
        if previous_goal is not None:
            self.history[-1].append(previous_goal[self.sdk]*self.sign-self.neutral)
        return self.target.copy()


class Feed:
    error = None

    def __init__(self):
        self.now = 1_000_000_000
        self.joints = [NS(q=0., dq=0., tau_est=0., temperature=[25, 26]) for _ in range(35)]
        self.state = NS(mode_pr=0, mode_machine=5, motor_state=self.joints, crc=112)
        self.imu = NS(quaternion=[1., 0., 0., 0.], gyroscope=[0., 0., 0.])
        self.crc = NS(Crc=lambda s: 112)
        self.inertial = NS(snapshot=lambda: ((self.now, self.imu), 0))
        self.image = np.full((18, 32), .4, dtype=np.float32)
        self.extra = self.frame_delay = 0
        self.last = None

    def wait(self, seconds):
        self.now += round(seconds*1.e9) + self.extra

    def snapshot(self):
        self.state.tick = self.now//pc.PERIOD_NS
        return (self.now, self.state), 0

    def image_at(self, t, *, diagnostic=False):
        self.last = (t-self.frame_delay, 0, 0.)
        return t-pc.LAG_NS-self.frame_delay, self.image

    def check_stream(self, now):
        pc.Depth.check_stream(self, now)

    def run(self, model):
        return pc.monitor(model, self, self.inertial, self, self.crc, lambda: self.now, self.wait)


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.f = Feed()
        self.p = Model()

    def test_model_clock_and_no_output(self):
        report = self.f.run(self.p)
        self.assertEqual(self.p.calls[:50], [(0., 0., True)]*50)
        self.assertEqual(self.p.calls[50], (.5, 0., True))
        self.assertEqual(self.p.calls[-1], (.5, .98, False))
        self.assertEqual((report["policy_cycles"], report["ankle_samples"]), (100, 200))
        self.assertEqual(report["motor_commands_sent"], 0)
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(report["transition_verified"] or report["support_verified"])
        self.assertFalse(report["transfer_allowed"])
        self.assertIn("fsm_id_unknown", report["entry_blockers"])
        self.assertIn("horizontal_speed_unknown", report["entry_blockers"])

    def test_actor_mapping_and_waist_signs(self):
        p = self.p
        p.sdk = np.array(pc.ACTOR_TO_SDK)
        p.sign[[2, 5, 8]] = -1.
        pc.check_mapping(p)
        self.assertEqual((p.sdk[4], p.sign[4]), (23, 1.))
        p.sdk[[3, 4]] = p.sdk[[4, 3]]
        with self.assertRaisesRegex(ValueError, "순서"):
            pc.check_mapping(p)
        p.sdk[[3, 4]] = p.sdk[[4, 3]]
        p.sign[8] = 1.
        with self.assertRaisesRegex(ValueError, "부호"):
            pc.check_mapping(p)

    def test_first_gap_is_not_a_successive_step(self):
        p = self.p
        p.sign[2], p.neutral[2] = -1., .1
        self.f.joints[26].q = .05
        p.target[2] = .5
        p.speed[4], p.target[4] = 2., .2
        report = self.f.run(p)
        detail = report["first_gap_detail"]
        self.assertEqual((detail["actor_index"], detail["sdk_index"], detail["actor_sign"]), (2, 26, -1))
        self.assertEqual((detail["measured_rad"], detail["target_rad"], detail["neutral_rad"]), (.05, .5, -.1))
        self.assertEqual(detail["history_goal_rad"], .05)
        self.assertAlmostEqual(detail["history_action"], -.15)
        self.assertAlmostEqual(detail["pd_ratio"], 1.5)
        self.assertAlmostEqual(detail["pose_to_speed_ratio"], 2.25)
        self.assertEqual(report["first_speed_joint"], "4")
        self.assertAlmostEqual(report["first_pose_to_speed_ratio"], 5.)
        self.assertEqual(report["target_step_over_cycles"], 0)
        self.assertIn("first_pose_gap_over_20ms_travel", report["entry_blockers"])
        self.assertIn("unclipped_pd_over_limit", report["entry_blockers"])
        self.assertNotIn("target_step_over_20ms_travel", report["entry_blockers"])

    def test_recorded_entry_evidence_never_grants_transfer(self):
        count = 60
        inputs = dict(q=np.zeros((count, 29)), dq=np.zeros((count, 29)),
                      tau_est=np.zeros((count, 29)), speed=np.zeros(count),
                      wxyz=np.tile(self.f.imu.quaternion, (count, 1)), gyro=np.zeros((count, 3)))
        frames = (np.arange(count), [self.f.image]*count)
        with tempfile.TemporaryDirectory() as root, patch.object(pc, "frames", return_value=frames):
            path = Path(root)

            def replay(**meta):
                (path/"manifest.json").write_text(json.dumps(meta))
                np.savez(path/"inputs.npz", **inputs)
                return pc.recorded(Model(), path)

            old = replay()
            self.assertIsNone(old["entry_fsm_id"])
            self.assertIn("skipped", old["teleop"])
            self.assertIn("fsm_mode_unknown", old["entry_blockers"])
            self.assertIn("fsm_id_not_802", replay(entry_fsm_id=1)["entry_blockers"])
            self.assertIn("fsm_mode_not_static", replay(entry_fsm_id=802, entry_fsm_mode=1)["entry_blockers"])
            inputs["speed"][51] = .5
            static = replay(entry_fsm_id=802, entry_fsm_mode=0)
            self.assertIn("skipped", static["teleop"])
            self.assertEqual((static["entry_fsm_id"], static["entry_fsm_mode"]), (802, 0))
            self.assertEqual(static["observed_warmup_peak_horizontal_m_s"], 0.)
            self.assertFalse(static["transfer_allowed"])
            self.assertFalse(static["transition_verified"])
            self.assertIn("support_unverified", static["entry_blockers"])
            self.assertIn("standard_upright_unverified", static["entry_blockers"])
            self.assertFalse(any(k.startswith("fsm_") for k in static["entry_blockers"]))
            inputs["speed"][50], inputs["gyro"][0, 0], inputs["dq"][10, 3] = .04, .09, .31
            moving = replay(entry_fsm_id=501, entry_fsm_mode=0)
            self.assertIn("horizontal_speed_over_sim_reference", moving["entry_blockers"])
            self.assertIn("joint_speed_over_sim_reference", moving["entry_blockers"])
            self.assertIn("torso_spin_over_sim_reference", moving["entry_blockers"])
            with self.assertRaisesRegex(ValueError, "FSM"):
                replay(entry_fsm_id=501, entry_fsm_mode=False)
            inputs["speed"][20] = np.nan
            with self.assertRaisesRegex(ValueError, "수평 속력"):
                replay()

    def test_damping_axis_and_torque_report(self):
        q = np.zeros(29)
        q[[23, 25, 26, 27]] = [.2, .15, -.67, .25]
        v = np.zeros(29)
        v[[11, 27]] = [4., 5.]
        for j, i in enumerate(self.p.sdk):
            self.f.joints[i].q, self.f.joints[i].dq = q[j], v[j]
        self.p.target = q.copy()
        self.p.target[0] = .4
        report = self.f.run(self.p)
        self.assertEqual(report["hip_cycles"], 50)
        self.assertEqual(report["damped_samples"], 200)
        self.assertEqual(report["peak_brake_nm"], 15.)
        self.assertEqual(report["first_gap_joint"], "0")
        self.assertEqual(report["unclipped_pd_over_samples"], 200)
        self.assertEqual(report["motor_commands_sent"], 0)
        self.assertAlmostEqual(pc.damp_retraction(q, q, v)[11], -.085)
        self.assertEqual(pc.ankle_torque(q[25:], v[25:], self.p.lower[25:], self.p.upper[25:])[2], -15.)

    def test_invalid_inputs(self):
        for field, value in (("mode_pr", 1), ("mode_machine", 0), ("crc", 0), ("motor_state", [])):
            with self.subTest(field=field), patch.object(self.f.state, field, value), self.assertRaises(ValueError):
                self.f.run(self.p)
        for field, value in (("temperature", [80, 21]), ("temperature", []),
                             ("tau_est", 31.), ("q", 1.01), ("dq", -11.), ("q", np.nan)):
            with self.subTest(field=field), patch.object(self.f.joints[0], field, value), self.assertRaises(ValueError):
                self.f.run(self.p)
        self.f.imu.quaternion = [0.]*4
        with self.assertRaisesRegex(ValueError, "쿼터니언"):
            self.f.run(self.p)
        self.assertEqual(len(self.p.calls), 0)

    def test_reordered_urdf_and_virtual_target(self):
        self.p.urdf[28, 1] = .02
        self.f.joints[0].q = .03
        with self.assertRaisesRegex(ValueError, "URDF.*28"):
            self.f.run(self.p)
        self.f.joints[0].q = 0.
        self.p.target[28] = .03
        with self.assertRaisesRegex(ValueError, "가상 목표"):
            self.f.run(self.p)

    def test_history_only_load_in_sdk_order(self):
        f = self.f
        f.joints[28-11].tau_est = 13.
        with patch.object(self.p, "step", wraps=self.p.step) as step:
            report = pc.monitor(self.p, f, f.inertial, f, f.crc, lambda: f.now, f.wait, prior="load")
        self.assertAlmostEqual(report["peak_history_offset_rad"], .05)
        self.assertFalse(report["prior_goal_verified"])
        self.assertAlmostEqual(step.call_args_list[50][1]["previous_goal"][17], .05)
        self.assertIsNone(step.call_args_list[51][1]["previous_goal"])
        self.assertEqual(report["motor_commands_sent"], 0)
        f.joints[17].q = .97
        with self.assertRaisesRegex(ValueError, "하중 환산"):
            pc.monitor(self.p, f, f.inertial, f, f.crc, lambda: f.now, f.wait, prior="load")

    def test_live_diagnostic_keeps_running_with_old_frames(self):
        self.f.frame_delay = pc.MAX_AGE - pc.LAG_NS + 1
        report = self.f.run(self.p)
        self.assertGreater(report["peak_frame_age_ms"], 40.)
        self.assertEqual(report["depth_over_40ms"], 100)
        self.assertEqual(report["policy_cycles"], 100)
        self.assertEqual(report["motor_commands_sent"], 0)

    def test_live_diagnostic_keeps_running_after_slow_inference(self):
        f = self.f
        original = self.p.step
        def slow_first(*args, **kwargs):
            if not self.p.calls:
                f.now += 30_000_000
            return original(*args, **kwargs)
        with patch.object(self.p, "step", side_effect=slow_first):
            report = f.run(self.p)
        self.assertEqual(report["policy_cycles"], 100)
        self.assertEqual(report["motor_commands_sent"], 0)
        self.assertEqual(report["max_cycle_ms"], 30.)
        self.assertEqual(report["max_policy_processing_ms"], 30.)
        self.assertEqual(report["max_due_to_finish_ms"], 30.)
        self.assertEqual(report["cycles_at_least_20ms"], 3)

    def test_read_only_sdk_snapshot_layout(self):
        packed = np.arange(94, dtype=np.float32)
        unpacked = pc.unpack_observation(packed.tobytes())
        self.assertEqual([len(a) for a in unpacked], [29, 29, 29, 4, 3])
        np.testing.assert_array_equal(np.concatenate(unpacked), packed)
        with self.assertRaises(ValueError):
            pc.unpack_observation(packed[:-1].tobytes())

    def test_native_and_python_diagnostics_match(self):
        f = self.f
        raw = np.zeros(94, dtype=np.float32)
        raw[87] = 1.
        def pair():
            return f.now, f.now, f.now//pc.PERIOD_NS, 112, raw.tobytes()
        report = pc._loop(pc.Shadow(self.p), None, None, f, None, lambda: f.now, f.wait,
                          read_pair=pair)
        self.assertEqual(report["motor_commands_sent"], 0)
        self.assertEqual(report["cycles_at_least_20ms"], 0)
        self.assertEqual(report["state_over_40ms"], 0)
        self.assertEqual(report["policy_cycles"], 100)
        self.assertEqual(self.p.calls, [(0., 0., True)]*50 +
                         [(.5, i*.02, i == 0) for i in range(50)])
        with self.assertRaisesRegex(ValueError, "진단 전용"):
            pc._loop(pc.Shadow(self.p), None, None, f, None, lambda: f.now, f.wait,
                     link=Mock(), read_pair=pair)

    def test_native_reader_failure_is_not_replaced_by_fallback(self):
        error = RuntimeError("LowState CRC 불일치")
        observer = NS(subscribe=Mock(return_value=object()), snapshot=Mock(side_effect=error))
        with patch.dict(sys.modules, {"_g1_observe": observer}), patch.object(pc.realsense, "_sdk"), \
                patch.object(pc, "depth_stream", return_value=contextlib.nullcontext(self.f)), \
                patch.object(pc, "sensors") as fallback:
            with self.assertRaisesRegex(RuntimeError, "CRC"):
                pc.live_monitor(self.p, "fake", 0, "load")
            fallback.assert_not_called()

    def test_live_readers_use_same_nonzero_inputs_and_teleop_speed(self):
        f = self.f
        f.meta = dict(depth_source="shared_z16", depth_scale_m=.00025, intrinsics={"fx": 350.})
        f.joints[3].q = float(np.float32(.045))
        f.joints[21].tau_est = float(np.float32(.12))
        f.imu.gyroscope[1] = float(np.float32(.01))
        raw = np.concatenate(pc.values(f.state, f.imu, f.crc)).astype(np.float32)
        def snapshot(_):
            return f.now, f.now, f.now//pc.PERIOD_NS, 112, raw.tobytes()
        observer = NS(subscribe=Mock(return_value=object()), snapshot=snapshot)
        with patch.dict(sys.modules, {"_g1_observe": observer}), patch.object(pc.realsense, "_sdk"), \
                patch.object(pc, "depth_stream", return_value=contextlib.nullcontext(f)), \
                patch.object(pc, "sensors", return_value=contextlib.nullcontext((f, f.inertial, f, f.crc))), \
                patch.object(pc.time, "monotonic_ns", lambda: f.now), patch.object(pc.time, "sleep", f.wait):
            a = pc.live_monitor(Model(), "fake", 0, "load")
            b = pc.live_monitor(Model(), "fake", 0, "load", "python")
        self.assertEqual(a.pop("state_reader"), "sdk2_cpp")
        self.assertEqual(b.pop("state_reader"), "sdk2_python")
        self.assertEqual(a, b)
        self.assertEqual((a["depth_source"], a["depth_scale_m"]), ("shared_z16", .00025))
        self.assertEqual(a["virtual_speed_mps"], .30)
        self.assertEqual(a["motor_commands_sent"], 0)

    def test_clock_faults(self):
        f = self.f
        for skew in [-1, -pc.LAG_NS-1]:
            with patch.object(f, "frame_delay", skew), self.assertRaisesRegex(ValueError, "영상"):
                f.run(self.p)
        with patch.object(f.inertial, "snapshot", lambda: ((f.now-pc.MAX_AGE-1, f.imu), 0)):
            self.assertGreater(f.run(self.p)["max_torso_imu_age_ms"], 40.)
        with patch.object(f.inertial, "snapshot", lambda: ((f.now+1, f.imu), 0)):
            with self.assertRaisesRegex(ValueError, "시각 역전"):
                f.run(self.p)
        f.state.tick = 3
        with patch.object(f, "snapshot", lambda: ((f.now, f.state), 0)):
            with self.assertRaisesRegex(ValueError, "tick"):
                f.run(self.p)
        with patch.object(f, "snapshot", lambda: (None, 0)):
            with self.assertRaisesRegex(ValueError, "동시 수신"):
                f.run(self.p)

    def test_changed_payload_can_share_tick_but_cannot_extend_freshness(self):
        f = self.f
        def sample():
            f.state.crc = f.now
            f.state.tick = f.now // interval
            return (f.now, f.state), 0
        f.crc.Crc = lambda state: state.crc
        with patch.object(f, "snapshot", sample):
            interval = pc.PERIOD_NS * 2
            self.assertEqual(f.run(self.p)["same_tick_new_payload"], 200)
            interval = 10**12
            self.assertGreater(f.run(self.p)["max_lowstate_age_ms"], 40.)

    def test_diagnostic_depth_matches_training_start_and_sixty_hz_replay(self):
        d = pc.Depth()
        d.meta["depth_scale_m"] = .001
        self.assertIsNone(d.image_at(0, diagnostic=True))
        # 60 Hz exposures rounded up to 5 ms ticks as in raw_eval.py.
        received = [0, 20, 35, 50, 70, 85, 100]
        selected = []
        for ms in range(0, 121, 20):
            while received and received[0] <= ms:
                d.queue.append((received.pop(0)*1_000_000, np.ones((18, 32), np.uint16)))
            selected.append(d.image_at(ms*1_000_000, diagnostic=True)[0]//1_000_000)
        self.assertEqual(selected, [0, 0, 20, 35, 50, 70, 100])
        self.assertEqual(d.image_at(145_000_000, diagnostic=True)[0], 100_000_000)

    def test_camera_selection(self):
        d = pc.Depth()
        d.meta["depth_scale_m"] = .001
        d.pixels = tuple(np.indices((18, 32)))
        d.domain = "clock"
        for n in (1, 2):
            stamp = dict(host_rx_monotonic_ns=16_000_000*n, frame_number=n,
                         device_timestamp_ms=16*n, device_timestamp_domain=d.domain)
            d.receive(np.full((18, 32), 1000*n, np.uint16), stamp)
        self.assertIsNone(d.image_at(35_999_999))
        at, a = d.image_at(51_999_999)
        self.assertEqual(at, 16_000_000)
        np.testing.assert_allclose(a, .4)
        with self.assertRaisesRegex(ValueError, "40 ms"):
            d.image_at(72_000_001)
        d.check_stream(72_000_000)
        with self.assertRaisesRegex(ValueError, "깊이 수신 중단"):
            d.check_stream(72_000_001)
        with self.assertRaisesRegex(ValueError, "시각"):
            d.receive(np.ones((18, 32), np.uint16), stamp)
        self.f.image.fill(0.)
        with self.assertRaisesRegex(ValueError, "깊이"):
            self.f.run(self.p)

    def test_no_implicit_interface_or_command_mode(self):
        for args in ([], ["--live"], ["--capture"], ["--capture", "--live"], ["--live", "--interface", "test", "--domain", "-1"], ["--arm"]):
            with patch.object(sys, "argv", ["test", *args]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    pc.main()

    def test_corrupted_bundle_and_private_fetch(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"model.tar"
            path.write_bytes(b"bad")
            with patch.object(pc, "BUNDLE_BYTES", 3), self.assertRaisesRegex(ValueError, "해시"):
                pc.bundle(path)
            path.unlink()
            data = b"verified"
            with patch.object(fetcher, "BUNDLE_BYTES", len(data)), \
                    patch.object(fetcher, "BUNDLE_SHA", hashlib.sha256(data).hexdigest()), \
                    patch.object(sys.stdin, "isatty", return_value=True), \
                    patch.object(fetcher.getpass, "getpass", return_value="mock"), \
                    patch.object(fetcher.http.client, "HTTPSConnection") as conn:
                response = conn.return_value.getresponse.return_value
                for response.status, response.read.return_value in [(302, data), (200, b"invalid")]:
                    with self.assertRaises(ValueError):
                        fetcher.fetch("x"*20, path)
                    self.assertFalse(path.exists())
                response.read.return_value = data
                with contextlib.redirect_stdout(io.StringIO()):
                    fetcher.fetch("x"*20, path)
                self.assertEqual(path.read_bytes(), data)
                with self.assertRaisesRegex(ValueError, "보존"):
                    fetcher.fetch("x"*20, path)
                self.assertEqual(conn.call_count, 3)
                self.assertEqual(conn.return_value.close.call_count, 3)


class StandaloneCapture(unittest.TestCase):
    def test_only_stable_valid_replies(self):
        client = NS(GetFsmId=lambda: (0, 501), GetFsmMode=lambda: (0, 0))
        self.assertEqual(stair_status.snapshot(client), (501, 0))
        for response in ((0, False), (False, 0), (1, None), (0, "0")):
            client.GetFsmMode = lambda: response
            with self.assertRaises(RuntimeError):
                stair_status.snapshot(client)
        ids = iter((501, 1))
        client.GetFsmId = lambda: (0, next(ids))
        client.GetFsmMode = lambda: (0, 0)
        with self.assertRaisesRegex(RuntimeError, "변경"):
            stair_status.snapshot(client)

    def test_capture_needs_two_static_snapshots_and_never_loads_b0(self):
        argv = ["test", "--capture", "--interface", "test-nic", "--domain", "7"]
        crc = object()
        for start, end in (([501, 0], [501, 0]), ([802, 0], [802, 0]), ([1, 0], None),
                           ([501, 1], None), ([802, 1], None), ([501, False], None),
                           ([501, 0], [501, 1]), ([501, 0], [802, 0]), ([802, 0], [501, 0])):
            replies = [NS(returncode=0, stdout=json.dumps(x)) for x in (start, end)]
            with patch.object(sys, "argv", argv), patch.object(pc, "B0") as policy, \
                    patch.object(pc, "bundle") as bundle, contextlib.redirect_stderr(io.StringIO()), \
                    patch.dict(sys.modules, {"unitree_sdk2py.utils.crc": NS(CRC=lambda: crc)}), \
                    patch.object(pc.subprocess, "run", side_effect=replies), \
                    patch.object(pc.stair_sensors, "capture", return_value=({}, [])) as capture, \
                    patch.object(pc.stair_sensors, "save") as save:
                self.assertEqual(pc.main(), 0 if end == start else 1)
                policy.assert_not_called()
                bundle.assert_not_called()
                if end is None:
                    capture.assert_not_called()
                else:
                    capture.assert_called_once_with("test-nic", 7, crc)
                if end == start:
                    save.assert_called_once_with(dict(entry_fsm_id=start[0], entry_fsm_mode=0,
                                                      end_fsm_id=end[0], end_fsm_mode=0),
                                                 [], Path("/workspace/runs"))
                else:
                    save.assert_not_called()

    def test_worker_only_accepts_static_802_before_opening_sensors(self):
        with patch.dict(sys.modules, {"pc2_stairs": pc}), patch.object(pc, "B0"), \
                patch.object(pc, "bundle"), patch.object(pc, "check_sdk"), \
                patch.object(pc.subprocess, "run") as read, patch.object(pc, "sensors") as sensors, \
                patch.object(stair_worker, "UserOutput") as output, patch.object(pc, "run_stairs") as run:
            for state in ([501, 0], [802, 1], [802, False], [802], [1000, 0]):
                read.return_value = NS(returncode=0, stdout=json.dumps(state))
                with self.assertRaisesRegex(ValueError, "FSM 802"):
                    stair_worker.run(NS(command=lambda: "hold"), "test-nic", 7)
            sensors.assert_not_called()
            output.assert_not_called()
            read.return_value = NS(returncode=0, stdout="[802, 0]")
            stair_worker.run(NS(command=lambda: "hold"), "test-nic", 7)
            sensors.assert_called_once()
            run.assert_called_once()
            output.return_value.close.assert_called_once_with()

    def test_missing_crc_aborts_before_device_access(self):
        module = NS(CRC=Mock(side_effect=OSError("crc_aarch64.so")))
        with patch.dict(sys.modules, {"unitree_sdk2py.utils.crc": module}), \
                patch.object(pc, "static_snapshot") as snapshot, \
                patch.object(pc.stair_sensors, "capture") as capture:
            with self.assertRaisesRegex(OSError, "crc_aarch64"):
                pc.capture_only("eth0", 0)
            snapshot.assert_not_called()
            capture.assert_not_called()


class StairLoop(unittest.TestCase):
    def setUp(self):
        self.p, self.f = Model(), Feed()
        self.p.sdk = np.array(pc.ACTOR_TO_SDK)
        self.p.sign[[2, 5, 8]] = -1
        self.p.reset = Mock()
        self.origin = self.f.now
        self.stop_at = 460
        self.link = NS(command=self.command, ready=Mock(), progress=Mock(), stage=Mock(side_effect=self.stage),
                       reject_forward=Mock(),
                       owned=False, speed=.30)

    def stage(self, frame, state, command, controller, check_time):
        if self.link.owned:
            check_time()

    def command(self):
        tick = (self.f.now-self.origin)//pc.PERIOD_NS
        self.link.owned = self.link.ready.called and tick > 200
        if tick >= self.stop_at:
            return "stop"
        return "forward" if 240 <= tick < 340 and not self.link.reject_forward.called else "hold"

    def run_loop(self):
        f = self.f
        return pc.run_stairs(self.p, f, f.inertial, f, f.crc, self.link, lambda: f.now, f.wait)

    def test_standing_replay_compares_policy_to_hold_and_frozen_depth_without_dds(self):
        n = 60
        inputs = dict(q=np.zeros((n, 29)), dq=np.zeros((n, 29)), tau_est=np.zeros((n, 29)),
                      wxyz=np.tile(self.f.imu.quaternion, (n, 1)), gyro=np.zeros((n, 3)))
        images = np.full((n, 18, 32), .125, dtype=np.float32)
        images[51:] = .25
        original = self.p.step

        def with_depth(*args, **kwargs):
            target = original(*args, **kwargs)
            target[pc.ACTOR_TO_SDK.index(3)] = args[4].mean()
            return target

        with tempfile.TemporaryDirectory() as root, patch.object(self.p, "step", side_effect=with_depth), \
                patch.object(pc, "frames", return_value=(np.arange(n), images)), \
                patch.object(pc, "sensors") as sensors, patch.object(pc, "static_snapshot") as snapshot, \
                patch.object(stair_worker, "UserOutput") as publisher:
            path = Path(root)
            (path/"manifest.json").write_text("{}")
            np.savez(path/"inputs.npz", **inputs)
            report = pc.replay_standing(self.p, path)
            self.assertEqual(report["history_cycles"], 51)
            self.assertEqual(report["compared_cycles"], 9)
            self.assertEqual(report["hold_measured_max_rad"], 0.)
            self.assertEqual(report["first_policy_hold_leg_max_rad"], .25)
            self.assertAlmostEqual(report["first_policy_hold_max_travel_ratio"], 1.25)
            self.assertEqual(report["frozen_depth_leg_max_rad"], .125)
            self.assertFalse(report["transfer_allowed"] or report["balance_verified"])
            self.assertEqual(report["motor_commands_sent"], 0)
            self.assertEqual(self.p.calls[-120:], ([(0., 0., True)]*52 + [(0., 0., False)]*8)*2)
            inputs["dq"][58, 3] = .31
            np.savez(path/"inputs.npz", **inputs)
            with self.assertRaisesRegex(ValueError, "정지 기록 범위"):
                pc.replay_standing(self.p, path)
            sensors.assert_not_called()
            snapshot.assert_not_called()
            publisher.assert_not_called()

    def test_static_recordings_replay_real_prepare_hold_and_first_forward(self):
        n = 60
        inputs = dict(q=np.zeros((n, 29)), dq=np.zeros((n, 29)), tau_est=np.zeros((n, 29)),
                      wxyz=np.tile(self.f.imu.quaternion, (n, 1)), gyro=np.zeros((n, 3)))
        meta = dict(entry_fsm_id=501, entry_fsm_mode=0, end_fsm_id=501, end_fsm_mode=0)
        with tempfile.TemporaryDirectory() as root, patch.object(
                pc, "frames", return_value=(np.arange(n), [self.f.image]*n)):
            path = Path(root)
            (path/"manifest.json").write_text(json.dumps(meta))
            np.savez(path/"inputs.npz", **inputs)
            self.p.target[4] = .1
            result = pc.recorded(self.p, path, "load")
            self.assertIn("fsm_id_not_802", result["entry_blockers"])
            self.assertFalse(result["transfer_allowed"])
            self.assertEqual(result["virtual_speed_mps"], .50)
            trial = result["teleop"]
            self.assertEqual(self.p.calls[-53:], [(0., 0., True)]*52+[(.30, 0., True)])
            self.assertEqual(trial["prepare"], dict(policy_cycles=51, motor_target=False))
            self.assertEqual([trial[k]["max_gap_rad"] for k in ("hold", "forward")], [0., .1])
            self.assertEqual(trial["forward"]["sdk_index"], 23)
            self.assertEqual(trial["forward"]["joint"], self.p.names[4])
            self.assertAlmostEqual(trial["forward"]["max_travel_ratio"], .5)
            self.assertEqual(trial["motor_commands_sent"], 0)
            for entry, end in ((501, 802), (802, 501), (1, 1)):
                (path/"manifest.json").write_text(json.dumps(dict(meta, entry_fsm_id=entry, end_fsm_id=end)))
                self.assertIn("skipped", pc.recorded(self.p, path, "load")["teleop"])
            meta.update(entry_fsm_id=802, end_fsm_id=802)
            (path/"manifest.json").write_text(json.dumps(meta))
            current = pc.recorded(self.p, path, "load")
            self.assertNotIn("fsm_id_not_802", current["entry_blockers"])
            self.assertFalse(current["transfer_allowed"])
            self.assertEqual(current["teleop"], trial)
            self.p.target[4] = .3
            failed = pc.recorded(self.p, path, "load")["teleop"]
            self.assertEqual(failed["stopped_at"], "forward")
            self.assertIn("1.500", failed["reason"])
            self.assertNotIn("forward", failed)
            self.p.target[4] = .1
            with patch.object(pc.Shadow, "observe", side_effect=ValueError("비교 목표 범위 이탈")):
                with self.assertRaisesRegex(ValueError, r'0\.50 m/s 비교 실패 .*teleop .*"forward"'):
                    pc.recorded(self.p, path, "load")
            (path/"manifest.json").write_text(json.dumps(dict(meta, end_fsm_mode=1)))
            self.assertIn("skipped", pc.recorded(self.p, path, "load")["teleop"])

    def test_sdk_ordered_forward_and_measured_position_hold(self):
        self.p.target[4] = .1
        self.p.kp[4], self.p.kd[4] = 20., 1.2
        frame = self.run_loop()
        self.p.reset.assert_called_once()
        self.link.ready.assert_called_once()
        self.assertEqual(self.link.stage.call_count, self.stop_at-201)
        self.assertEqual(self.link.progress.call_count, 2)
        self.assertEqual(self.p.calls[:60], [(0., 0., True)]*60)
        self.assertEqual(self.p.calls[60], (.30, 0., True))
        self.assertEqual(self.p.calls[61], (.30, .02, False))
        self.assertEqual(self.p.calls[85:], [(0., 0., True)]*30)
        frames = [call.args[0] for call in self.link.stage.call_args_list]
        self.assertEqual(frames[0].q[23], 0.)
        self.assertEqual((frames[39].q[23], frames[39].kp[23], frames[39].kd[23]), (.1, 20., 1.2))
        self.assertEqual(frame.q[23], 0.)
        self.assertFalse(np.any(frame.dq) or np.any(frame.tau))

    def test_stop_latches_position_and_requires_stationary_samples_before_return(self):
        def change_position():
            tick = (self.f.now-self.origin)//pc.PERIOD_NS
            if tick >= 340:
                self.f.joints[23].q = .04 if tick == 340 else .05
            return self.command()
        self.link.command = change_position
        self.stop_at = 340 + pc.READY_TICKS
        can_return = []
        self.link.stage.side_effect = lambda frame, state, cmd, ctrl, check: can_return.append(ctrl.can_return)
        self.assertEqual(self.run_loop().q[23], .04)
        self.assertEqual(can_return[-2:], [False, True])

    def test_stage_checks_stream_age_separately_from_delayed_policy_input(self):
        self.f.frame_delay = pc.MAX_AGE-pc.LAG_NS
        self.stop_at = 204
        self.assertIsNotNone(self.run_loop())

        def stale_stream(frame, state, command, controller, check_time):
            if self.link.owned:
                self.f.last = (self.f.now-pc.MAX_AGE-1, 0, 0.)
                check_time()

        self.f.now = self.origin
        self.link.stage.side_effect = stale_stream
        with self.assertRaisesRegex(ValueError, "깊이 수신 중단"):
            self.run_loop()

    def test_no_automatic_forward_and_early_stop(self):
        self.link.command = lambda: "stop" if self.f.now-self.origin >= 9_000_000_000 else "hold"
        self.assertIsNone(self.run_loop())
        self.link.ready.assert_called_once()
        self.link.stage.assert_not_called()
        self.assertEqual(self.link.progress.call_count, 8)
        self.assertEqual(self.p.calls, [(0., 0., True)]*450)
        self.link.command = lambda: "stop"
        self.assertIsNone(self.run_loop())
        self.link.command = lambda: "forward"
        with self.assertRaisesRegex(ValueError, "준비 전"):
            self.run_loop()

    def test_unsent_elbow_prediction_cannot_seed_first_owned_hold(self):
        elbow = pc.ACTOR_TO_SDK.index(18)
        self.p.names[elbow] = "left_elbow_joint"
        self.p.target[elbow] = 1.297*.02*self.p.speed[elbow]
        self.stop_at = 211

        def take_over():
            command = self.command()
            if self.link.owned:
                # First owned sample arrives between 50 Hz decisions.
                self.f.joints[18].q = -.04 if self.f.now-self.origin == 201*pc.PERIOD_NS else -.05
            return command

        self.link.command = take_over
        self.assertEqual(self.run_loop().q[18], -.04)
        self.link.ready.assert_called_once()
        self.link.reject_forward.assert_not_called()
        self.assertEqual([c.args[0].q[18] for c in self.link.stage.call_args_list], [-.04]*10)

    def test_first_forward_rate_violation_preserves_hold(self):
        self.p.target[4] = .3
        self.assertEqual(self.run_loop().q[23], 0.)
        self.link.ready.assert_called_once()
        self.link.reject_forward.assert_called_once()
        self.assertRegex(self.link.reject_forward.call_args.args[0], "첫 자세.*4.*1.500")
        self.assertEqual(sum(speed > 0 for speed, _, _ in self.p.calls), 1)
        self.assertTrue(all(c.args[2] == "hold" and c.args[0].q[23] == 0.
                            for c in self.link.stage.call_args_list))

    def test_first_forward_torque_violation_preserves_hold(self):
        self.p.target[4] = .15
        self.p.effort[4] = 10.
        self.assertEqual(self.run_loop().q[23], 0.)
        self.link.reject_forward.assert_called_once()
        self.assertRegex(self.link.reject_forward.call_args.args[0], "PD.*4.*1.500")

    def test_rejected_first_forward_cannot_hide_unsafe_hold(self):
        def drift():
            if self.f.now-self.origin >= 240*pc.PERIOD_NS:
                self.f.joints[23].q = .35
            return self.command()

        self.link.command = drift
        self.p.target[4] = .60
        with self.assertRaisesRegex(ValueError, "PD.*4.*1.167"):
            self.run_loop()
        self.link.reject_forward.assert_not_called()
        self.assertEqual(self.link.stage.call_count, 240-201)

    def test_second_target_and_repeated_pd_are_checked(self):
        def change():
            if self.f.now - self.origin >= 244*pc.PERIOD_NS:
                self.p.target[4] = -.15
            return self.command()
        self.link.command = change
        self.p.target[4] = .15
        with self.assertRaisesRegex(ValueError, "목표 변화.*4.*1.500"):
            self.run_loop()

        def overload():
            if self.f.now - self.origin >= 202*pc.PERIOD_NS:
                self.f.joints[23].q = .5
            return self.command()
        self.f.now = self.origin
        self.p.target[4] = 0.
        self.link.command = overload
        self.p.calls.clear()
        with self.assertRaisesRegex(ValueError, "PD.*4"):
            self.run_loop()
        self.assertEqual(len(self.p.calls), 51)

    def test_faults_preempt_readiness(self):
        self.f.imu.gyroscope[1] = .09
        with self.assertRaisesRegex(ValueError, "몸통 각속도"):
            self.run_loop()
        self.f.imu.gyroscope[1] = 0.
        self.f.joints[23].dq = .31
        with self.assertRaisesRegex(ValueError, "관절 속도.*4"):
            self.run_loop()
        self.f.joints[23].dq = 0.
        self.f.frame_delay = pc.MAX_AGE
        with self.assertRaisesRegex(ValueError, "영상"):
            self.run_loop()
        self.link.ready.assert_not_called()

    def test_preparation_tolerates_late_wake_and_slow_inference_without_output(self):
        original = self.p.step
        def slow_first(*args, **kwargs):
            if not self.p.calls:
                self.f.now += 30_000_000
            return original(*args, **kwargs)

        def wait_for_owner():
            if self.link.ready.called:
                return "stop"
            self.f.extra = pc.LAG_NS if not self.p.calls else 0
            return "hold"

        self.link.command = wait_for_owner
        with patch.object(self.p, "step", side_effect=slow_first):
            self.assertIsNone(self.run_loop())
        self.link.stage.assert_not_called()
        self.link.ready.assert_called_once()
        self.assertFalse(self.link.owned)
        self.assertEqual(len(self.p.calls), 51)
        self.assertIn("지연 2회", self.link.progress.call_args.args[0])

    def test_late_wake_after_ownership_still_stops_before_stage(self):
        self.link.ready.side_effect = lambda: setattr(self.f, "extra", pc.LAG_NS)
        with self.assertRaisesRegex(ValueError, "실시간 처리 지연"):
            self.run_loop()
        self.assertTrue(self.link.owned)
        self.link.stage.assert_not_called()

    def test_slow_inference_after_ownership_still_stops_before_stage(self):
        original = self.p.step
        def slow_owned(*args, **kwargs):
            if self.link.owned:
                self.f.now += pc.LAG_NS
            return original(*args, **kwargs)
        with patch.object(self.p, "step", side_effect=slow_owned):
            with self.assertRaisesRegex(ValueError, "단일 주기 처리 지연"):
                self.run_loop()
        self.assertEqual(self.link.stage.call_count, 3)

    def test_continuous_depth_never_accepts_unexpected_return(self):
        depth = pc.Depth()
        with patch.object(pc.realsense, "record") as record:
            depth.collect(continuous=True)
            self.assertIsNone(record.call_args.args[0])
            self.assertIn("스트림 종료", depth.error)


class LocalLink(unittest.TestCase):
    """Use the SDK's IDL and CRC in memory. No DDS participant or writer."""

    def setUp(self):
        publisher = patch("unitree_sdk2py.core.channel.ChannelPublisher", autospec=True)
        self.factory = publisher.start()
        self.addCleanup(publisher.stop)
        self.writer = self.factory.return_value
        self.writer.Write.return_value = True
        self.parent, worker = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(self.parent.close)
        self.addCleanup(worker.close)
        self.parent.setblocking(False)
        self.now = 3.
        self.link = Link(worker, lambda: self.now)
        self.link.output = UserOutput()
        self.state = NS(mode_pr=0, mode_machine=5)
        self.frame = pc.JointFrame(*(np.arange(1, 30)/128. + i for i in range(5)))
        self.controller = NS(can_return=False)
        self.check_time = Mock()

    def stage(self, command):
        self.link.stage(self.frame, self.state, command, self.controller, self.check_time)

    def authorize(self):
        self.link.ready()
        self.assertEqual(self.parent.recv(64), b"ready")
        self.parent.send(b"owner 4")
        self.assertEqual(self.link.command(), "hold")

    def start(self):
        self.authorize()
        self.stage("hold")
        self.assertEqual(self.parent.recv(64), b"active")
        self.assertEqual(self.link.writes, 1)
        self.writer.Write.reset_mock()
        self.check_time.reset_mock()

    def forward(self):
        self.parent.send(b"i 3.5 0.30")
        self.assertEqual(self.link.command(), "forward")
        self.assertEqual(self.link.speed, .30)

    def test_no_output_during_warmup_or_while_still_in_802(self):
        self.parent.send(b"owner 4")
        with self.assertRaisesRegex(RuntimeError, "준비 전"):
            self.link.command()
        self.stage("hold")
        self.link.ready()
        self.stage("hold")
        self.parent.send(b"i 4 0.3")
        with self.assertRaisesRegex(RuntimeError, "준비 전"):
            self.link.command()
        self.assertFalse(self.link.owned)
        self.writer.Write.assert_not_called()
        self.parent.close()
        self.assertEqual(self.link.command(), "stop")

    def test_user_output_sdk_order_slots_and_crc_roundtrip(self):
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        self.factory.assert_called_once_with("rt/user_lowcmd", LowCmd_)
        self.writer.Init.assert_called_once_with()
        self.authorize()
        self.stage("hold")
        self.check_time.assert_called_once_with()
        self.writer.Write.assert_called_once_with(self.link.output.msg, timeout=.001)
        msg = LowCmd_.deserialize(self.writer.Write.call_args.args[0].serialize())
        self.assertEqual((msg.mode_pr, msg.mode_machine), (0, 5))
        self.assertEqual(len(msg.motor_cmd), 35)
        self.assertEqual(CRC().Crc(msg), msg.crc)
        for j, motor in enumerate(msg.motor_cmd):
            self.assertEqual(motor.mode, 0)
            expected = tuple(field[j] for field in self.frame) if j < 29 else (0.,)*5
            self.assertEqual((motor.q, motor.dq, motor.kp, motor.kd, motor.tau), expected)
        msg.motor_cmd[28].q += .1
        self.assertNotEqual(CRC().Crc(msg), msg.crc)
        self.link.output.close()
        self.writer.Close.assert_called_once_with()

    def test_failed_first_write_never_acknowledges_active(self):
        self.authorize()
        self.writer.Write.return_value = False
        with self.assertRaisesRegex(RuntimeError, "전송 미확인"):
            self.stage("hold")
        self.assertEqual(self.link.writes, 0)
        self.assertFalse(self.link.started)
        with self.assertRaises(BlockingIOError):
            self.parent.recv(64)

    def test_rechecks_forward_expiry_and_queued_stop_after_inference(self):
        self.start()
        self.forward()
        self.parent.send(b"k")
        self.stage("forward")
        self.assertEqual(self.link.command(), "hold")
        self.forward()
        self.now = 3.5
        self.stage("forward")
        self.assertEqual(self.link.command(), "hold")
        self.writer.Write.assert_not_called()
        self.stage("hold")
        self.writer.Write.assert_called_once()

    def test_rechecks_owner_expiry_and_sensor_age_before_writing(self):
        self.start()
        self.forward()
        self.check_time.side_effect = ValueError("stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.stage("forward")
        self.now = 4.
        with self.assertRaisesRegex(RuntimeError, "FSM 1000 확인 만료"):
            self.stage("forward")
        self.writer.Write.assert_not_called()

    def test_stop_wins_over_forward_in_same_input_batch(self):
        self.start()
        self.forward()
        self.parent.send(b"k")
        self.parent.send(b"i 3.7 0.3")
        self.stage("forward")
        self.writer.Write.assert_not_called()
        self.assertEqual(self.link.command(), "hold")

    def test_rejected_first_step_cancels_repeats_but_keeps_hold(self):
        self.start()
        self.forward()
        self.parent.send(b"i 3.7 0.3")
        self.link.reject_forward("left_elbow_joint")
        self.assertIn("status blocked 첫 전진 거부", self.parent.recv(512).decode())
        self.stage("hold")
        self.writer.Write.assert_called_once()
        self.assertEqual(self.link.command(), "hold")
        self.parent.send(b"k")
        self.assertEqual(self.link.command(), "hold")
        self.forward()

    def test_invalid_speed_and_deadline_never_authorize_forward(self):
        self.start()
        for packet in (b"i 4 0", b"i 4 .31", b"i 4 nan", b"i 3 .3", b"i 4.1 .3"):
            self.parent.send(packet)
            with self.subTest(packet=packet), self.assertRaisesRegex(RuntimeError, "기한 또는 속도"):
                self.link.command()
            self.assertEqual(self.link.command(), "hold")
        self.writer.Write.assert_not_called()

    def test_release_requires_stable_hold_then_blocks_further_writes(self):
        self.start()
        self.parent.send(b"return")
        self.stage("hold")
        self.assertEqual(self.parent.recv(64), b"unstable")
        self.assertTrue(self.link.owned)
        self.controller.can_return = True
        self.parent.send(b"return")
        self.stage("hold")
        self.assertEqual(self.parent.recv(64), b"released")
        self.assertFalse(self.link.owned)
        self.stage("hold")
        self.writer.Write.assert_called_once()

    def test_revocation_drops_in_flight_command_and_all_future_output(self):
        self.start()
        self.forward()
        self.parent.send(b"revoke")
        self.stage("forward")
        self.assertEqual(self.link.command(), "stop")
        self.stage("hold")
        self.writer.Write.assert_not_called()

    def test_disconnect_cancels_forward_and_allows_only_final_hold(self):
        self.start()
        self.forward()
        self.parent.close()
        self.stage("forward")
        self.writer.Write.assert_not_called()
        self.assertEqual(self.link.command(), "hold")
        self.stage("hold")
        self.assertEqual(self.link.command(), "stop")
        self.stage("hold")
        self.writer.Write.assert_called_once()
