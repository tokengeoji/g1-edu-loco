# Author: Codex
"""Tick-level differential checks against the independent CPU judge and point-motion code."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from simulation.isaaclab.stair_contact_motion import ContactMotion, LEGACY, MATERIAL, POST
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_course import FLOOR, LANDING, Contact
from simulation.isaaclab.stair_gpu_judge import PhysXContactReducer, REASONS, SequentialGPUJudge
from simulation.isaaclab.stair_sequential import SequentialContact, SequentialTracker, TERMS, hardware_trip, panel

ANKLES = ((0, 1), (2, 3))


class TensorParity(unittest.TestCase):
    def test_policy_costs_once_and_lane_reset(self):
        courses = panel(1, 2)
        judge = SequentialGPUJudge(courses, [35., 35.], "cpu")
        cpu = [SequentialTracker(c, 35., ANKLES) for c in courses]
        zero = torch.zeros(2, dtype=torch.bool)
        pose = torch.tensor([[0., 0., 2., 1., 0., 0., 0.], [0., 64., 2., 1., 0., 0., 0.]])
        state = dict(torso_pose=pose, torso_vel=torch.zeros(2, 6), foot_pose=pose[:, None].expand(-1, 2, -1))
        loads = torch.zeros((2, len(judge.surfaces), 2), dtype=torch.float64)
        moments = torch.zeros((*loads.shape, 3), dtype=torch.float64)
        contacts = [[], []]
        for i, course in enumerate(courses):
            name = cpu[i].route[0]
            left, right = course.tread_bounds[name]
            # Two points, one foot. The loaded center lies 1 mm beyond the inset.
            for foot, load, x, y, speed in [(0, 80., left-.005, 0., .1), (0, 80., left+.003, 0., .3),
                                           (1, 0. if i == 0 else 180., right-.05, course.half_width-.01, .4)]:
                point = (x, y + i*64., 0.)
                contacts[i].append(SequentialContact(name, foot, load, 9., True, point, horizontal_m_s=speed))
                idx = i, judge.surfaces[name], foot
                loads[idx] += load
                moments[idx] += load * torch.tensor([*point[:2], speed], dtype=torch.float64)
            # Ignore an unloaded top contact and a loaded side wall.
            contacts[i].append(Contact(name, 1, 500., 30., False))
        for decision in range(3):
            if decision == 2:
                judge.reset(torch.tensor([0]), [35.])
                cpu[0] = SequentialTracker(courses[0], 35., ANKLES)
            raw = torch.full((2, 29), 1. + decision)
            for i in range(2):
                cpu[i].record_action(raw[i].numpy(), lane_y=i*64.)
            for substep in range(10):
                terms, _ = judge.step(state, pose[:, 1], loads, loads*9., zero, zero, ~zero, zero,
                                      raw=raw if substep == 0 else None, moments=moments)
                for i in range(2):
                    reward, _ = cpu[i].step((0., 0., 2.), np.zeros(3), 1., contacts[i], None, None, None,
                                            foot_xyz=[(0., 0.)]*2, nonfoot_impact=None, yaw_rate=0.)
                    np.testing.assert_allclose(terms[i], [reward[k] for k in TERMS], atol=1e-12, rtol=0.)
                    sampled = float(substep == 0)
                    self.assertAlmostEqual(reward["edge_penetration"], -.08 * (i+1) * sampled)
                    self.assertAlmostEqual(reward["feet_slide"], -.008 * (.2 + .4*i) * sampled)
                    changed = decision == 1 or (decision == 2 and i == 1)
                    self.assertAlmostEqual(reward["action_rate"], -.0001 * 29 * changed * sampled)
                    self.assertAlmostEqual(reward["time"], -.004 * sampled)
        self.assertEqual(judge.policy_metrics["support_feet"].tolist(), [1, 2])
        self.assertEqual(judge.policy_metrics["action_delta_sq"].tolist(), [0., 29.])

    def test_nine_term_tick_ledger(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        courses = panel(1, 8)
        n = len(courses)
        # Lane 1 times out after arrival. Lane 6 times out before finishing.
        courses[1].horizon_s = 1.3
        courses[6].horizon_s = .031
        mass = np.arange(n) + 34.
        cpu = [SequentialTracker(c, m, ANKLES) for c, m in zip(courses, mass)]
        gpu = SequentialGPUJudge(courses, mass, device)
        origins = torch.arange(n, device=device, dtype=torch.float32) * 3
        alive = np.ones(n, bool)
        counts = torch.zeros(3, n, 29, device=device, dtype=torch.int32)
        q = torch.zeros(n, 29, device=device)
        bounds = q.double().new_tensor([[-1.] * 29, [1.] * 29])
        cap = torch.ones_like(q)
        cpu_sums, gpu_sums = np.zeros((2, n, len(TERMS)))
        cpu_awards, gpu_awards = np.zeros((2, n, len(TERMS)), dtype=int)
        death = {}
        for t in range(1, 1400):
            xyz = np.zeros((n, 3), np.float32)
            signals = np.zeros((n, len(gpu.surfaces), 2))
            contacts = [[] for _ in courses]
            failed = np.zeros(n, bool)
            is_floor, body_hit, fallen = np.zeros((3, n), bool)
            for i, c in enumerate(courses):
                route = c.up_treads + c.down_treads
                # Each tread is supported by a single foot for precisely 20 ticks.
                level = (t-501) // 20
                name = c.approach_name if t <= 500 else (route[level] if level < len(route) else LANDING)
                x = 0. if t <= 500 else next(b["pos"][0] for b in c.boxes if b["name"] == name)
                xyz[i] = x, 0., c.support_height((x, 0.)) + .75
                feet = (level % 2,) if name in route else (0, 1)
                for foot in feet:
                    contacts[i].append(Contact(name, foot, 200., .125, True, (x, 3.*i, 0.)))
                    signals[i, gpu.surfaces[name], foot] = 200.
                if (i, t) in ((2, 605), (3, 5), (5, 51)):
                    contacts[i].append(Contact(FLOOR, 0, .01, 0., False))
                    is_floor[i] = True
                fallen[i] = (i, t) in ((3, 5), (4, 8), (5, 51))
                body_hit[i] = (i, t) in ((3, 5), (4, 8), (5, 51), (7, 13))
            failed[5] = t == 51
            dq = torch.zeros_like(q)
            dq[5, 9] = 2. if t >= 2 else 0.
            counts, tripped = hardware_trip(q, dq, q, bounds, cap, cap, counts)
            invalid = tripped.any((0, 2))
            pose = torch.zeros(n, 7, device=device)
            pose[:, :3] = torch.as_tensor(xyz, device=device)
            pose[:, 1] += origins
            pose[:, 3] = 1.
            pose[:, 4] = torch.as_tensor(fallen, device=device)
            state = dict(torso_pose=pose, torso_vel=torch.zeros(n, 6, device=device),
                         foot_pose=pose[:, None].expand(-1, 2, -1))
            loads = torch.as_tensor(signals, device=device)
            sample = t % 10 == 1
            raw = q.new_full(q.shape, float(t)) if sample else None
            moments = torch.stack((loads * pose[:, 0, None, None], loads * origins[:, None, None], loads * .125), -1)
            terms, reasons = gpu.step(state, origins, loads, loads*.125,
                                      torch.as_tensor(is_floor, device=device), torch.as_tensor(body_hit, device=device),
                                      torch.as_tensor(alive, device=device), invalid, raw=raw, moments=moments)
            expected = np.zeros((n, len(TERMS)))
            outcomes = np.zeros(n, int)
            for i in np.flatnonzero(alive):
                if sample:
                    cpu[i].record_action(np.full(29, t), lane_y=3.*i)
                if failed[i]:
                    reason = "hardware_limit_exceeded"
                    reward = cpu[i].terminate(reason)
                else:
                    reward, reason = cpu[i].step(xyz[i], np.zeros(3, np.float32), -1. if fallen[i] else 1.,
                                                 contacts[i], None, None, None, foot_xyz=(xyz[i], xyz[i]),
                                                 nonfoot_impact=body_hit[i], yaw_rate=0.)
                expected[i] = [reward.get(key, 0.) for key in TERMS]
                outcomes[i] = REASONS.index(reason)
                if reason:
                    death[i] = (t, reason)
                    alive[i] = False
            actual = terms.cpu().numpy()
            np.testing.assert_array_equal(reasons.cpu().numpy(), outcomes)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(gpu.tick.cpu().numpy(), [c.tick for c in cpu])
            cpu_sums += expected
            gpu_sums += actual
            cpu_awards += expected != 0.
            gpu_awards += actual != 0.
            if not alive.any():
                break
        self.assertEqual(death, {0: (1080, "complete"), 1: (650, "deadline"), 2: (605, "course_exit"),
                                 3: (5, "course_exit"), 4: (8, "fall"), 5: (51, "hardware_limit_exceeded"),
                                 6: (16, "deadline"), 7: (13, "body_collision")})
        self.assertEqual(cpu_sums[1, TERMS.index("unfinished")], 0.)
        self.assertEqual(cpu_sums[6, TERMS.index("unfinished")], -2.)
        np.testing.assert_array_equal(gpu_awards, cpu_awards)
        np.testing.assert_allclose(gpu_sums, cpu_sums, atol=1e-5, rtol=0)
        np.testing.assert_allclose(gpu.value_load.cpu(), [t.value_load for t in cpu], atol=1e-7)
        np.testing.assert_allclose(gpu.value_slip_speed.cpu(), [t.value_slip_speed for t in cpu], atol=1e-7)
        saved = gpu.tick.clone()
        ids = torch.tensor([0, 3], device=device)
        gpu.reset(ids, [40., 41.])
        saved[ids] = 0
        torch.testing.assert_close(saved, gpu.tick)
        self.assertFalse(gpu.destination[ids].any())
        self.assertFalse(gpu.value_load[ids].any())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA PhysX tensor path required")
class GPUParity(unittest.TestCase):
    def test_float32_boundaries(self):
        courses = panel(1, 512)
        n = len(courses)
        rng = np.random.default_rng(331)
        # Include velocities on both sides of the norm threshold in float32.
        velocity = rng.normal(size=(n, 3)).astype(np.float32)
        velocity *= np.float32(.1) / np.linalg.norm(velocity, axis=1)[:, None]
        gpu = SequentialGPUJudge(courses, np.full(n, 35.), "cuda")
        xyz = np.empty((n, 3), np.float32)
        for i, c in enumerate(courses):
            xyz[i] = 0., 0., c.support_height((0., 0.)) + .8
        pose = torch.zeros(n, 7, device="cuda")
        pose[:, :3] = torch.as_tensor(xyz, device="cuda")
        pose[:, 3] = 1.
        state = dict(torso_pose=pose, foot_pose=pose[:, None].expand(-1, 2, -1),
                     torso_vel=torch.zeros(n, 6, device="cuda"))
        state["torso_vel"][:, :3] = torch.as_tensor(velocity, device="cuda")
        loads = torch.zeros((n, len(gpu.surfaces), 2), device="cuda", dtype=torch.float64)
        loads[gpu.ids, gpu.approach] = 200.
        zero = torch.zeros(n, device="cuda", dtype=torch.bool)
        gpu.step(state, pose[:, 1], loads, loads*0., zero, zero, ~zero, zero)
        np.testing.assert_array_equal(gpu.start_hold.cpu(), [np.linalg.norm(v) <= .1 for v in velocity])

        # Check the side="right" selection on both float32 neighbors of every box edge.
        for side in (-np.inf, np.inf):
            x = np.array([np.nextafter(np.float32(c._edges[i % len(c.boxes)]), np.float32(side))
                          for i, c in enumerate(courses)])
            actual = gpu.box_index(torch.as_tensor(x, device="cuda")[:, None])[:, 0]
            expected = [min(len(c.boxes)-1, np.searchsorted(c._edges, value, side="right"))
                        for c, value in zip(courses, x)]
            np.testing.assert_array_equal(actual.cpu(), expected)

    def test_ragged_physx_contact_buffers(self):
        courses = panel(1, 4)
        bodynames = ("left_ankle_roll_link", "right_ankle_roll_link", "pelvis", "torso_link", "elbow")
        n = len(courses)
        env = SimpleNamespace(courses=courses, count=n, terrain_sensor_links=bodynames, contact_views=[],
                              device="cuda", active_t=torch.ones(n, device="cuda", dtype=torch.bool),
                              lane_z_t=torch.arange(n, device="cuda", dtype=torch.float32)*.2)
        rng = np.random.default_rng(4321)
        raw = []
        for i, c in enumerate(courses):
            names = c.surface_names
            counts = np.zeros((len(bodynames), len(names)), np.int32)
            starts = np.full_like(counts, -1)
            rows = np.zeros((128, 8), np.float32)
            # Sparse, non-monotone starts with >8 contacts on one pair, and unrelated loaded non-foot links.
            for body, name, first, count in ((0, c.approach_name, 70, 11), (1, c.approach_name, 35, 3),
                                            (1, FLOOR, 15, 1), (4, LANDING, 100, 2),
                                            (2, LANDING, 3, 2)):
                k = names.index(name)
                counts[body, k], starts[body, k] = count, first
                rr = rows[first:first+count]
                rr[:, 0] = rng.random(count) * 100
                rr[:, 1:4] = rng.normal(size=(count, 3))
                rr[:, 4:7] = [0, 0, 1] if name != FLOOR else [1, 0, 0]
                if body == 0:
                    rr[0, 6] = np.float32(.95)  # Stored below the double-precision 0.95 predicate.
                if (body == 2 and i % 2 == 0) or (name == FLOOR and i % 2 == 1):
                    rr[:, 0] = -1.
            data = tuple(torch.as_tensor(a.copy(), device="cuda")
                         for a in (rows[:, 0:1], rows[:, 1:4], rows[:, 4:7], rows[:, 7:8], counts, starts))
            env.contact_views.append((names, [i], SimpleNamespace(get_contact_data=lambda dt, data=data: data)))
            raw.append((names, rows, counts, starts))
        def state():
            pose = rng.normal(size=(n, 2, 7)).astype(np.float32)
            pose[:, :, 3:] /= np.linalg.norm(pose[:, :, 3:], axis=-1, keepdims=True)
            return {"foot_pose": torch.from_numpy(pose).cuda(),
                    "foot_vel": torch.tensor(rng.normal(size=(n, 2, 6)), device="cuda", dtype=torch.float32)}
        before, after = state(), state()
        reducer = PhysXContactReducer(env)
        for method in (LEGACY, POST, MATERIAL):
            env.slip_estimator = method
            loads, speed, floor, impact = reducer.read(before, after)
            ref_load, ref_speed = np.zeros((2, n, len(reducer.surfaces), 2))
            motion = ContactMotion(method, before["foot_pose"].cpu().numpy(), after["foot_pose"].cpu().numpy(),
                                   before["foot_vel"].cpu().numpy(), after["foot_vel"].cpu().numpy(), .002)
            for i, (names, rows, counts, starts) in enumerate(raw):
                for f in (0, 1):
                    for s in np.flatnonzero(counts[f]):
                        first = starts[f, s]
                        rr = rows[first:first+counts[f, s]].copy()
                        rr[:, 3] -= env.lane_z_t[i].item()
                        for row, slip in zip(rr, motion.tangent_speeds((i, f), rr[:, 1:4], rr[:, 4:7])):
                            if row[0] > 0 and row[6] >= MIN_TOP_NORMAL_Z:
                                k = reducer.surfaces[names[s]]
                                ref_load[i, k, f] += float(row[0])
                                ref_speed[i, k, f] += float(row[0])*float(slip)
            np.testing.assert_array_equal(loads.cpu(), ref_load)
            np.testing.assert_allclose(speed.cpu(), ref_speed, rtol=2e-7, atol=1e-7)
            np.testing.assert_array_equal(floor.cpu(), [True, False, True, False])
            np.testing.assert_array_equal(impact.cpu(), [False, True, False, True])


if __name__ == "__main__":
    unittest.main()
