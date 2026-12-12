# Author: Codex (IIC)
"""Regressions for censoring, geometric matching and fixed-body depth comparisons."""
import copy
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from simulation.isaaclab.stair_safe_step_archive import command_window, departure_strike_motion, first_support_timing
from simulation.isaaclab.stair_vision_metrics import analyze, contact_from_manifest, foot_metrics
from simulation.isaaclab.stair_vision_probe import PhysicsTrace


def fixture():
    ticks = np.arange(13)
    lanes = []
    for i, mode in enumerate(("normal", "masked", "swapped")):
        event = dict(tick=8+i, foot="left", kind="riser" if i==0 else "top")
        lanes.append(dict(slot=i, pair_id="near-05-0", course="up", rise_m=.05, going_m=.25,
                          seed=0, mode=mode, distance="near", first_riser_x_m=.25,
                          first_tread_z_m=.05, start_surface_z_m=0., initial_state_sha256="same",
                          landmark="sole lower-front toe", end_tick=12, outcome="deadline",
                          first_stair_contact=event if i<2 else None))
    x = np.broadcast_to((ticks*.04)[:,None,None], (len(ticks),3,2)).copy()
    z = np.zeros_like(x)
    z[4:,0,0] = .03
    z[5:,1,0] = .07
    z[8:,0,0] = 2.  # contact and later must be excluded
    decisions = ticks[::2]
    command = np.zeros((len(decisions),3,3))
    command[1:,:,0] = .5
    actions = np.zeros((len(decisions),3,3,29))
    actions[:,:,1] = .1
    actions[:,:,2] = -.2
    arrays = dict(physics_tick=ticks, policy_physics_tick=decisions, foot_x=x, foot_z=z,
                  active=np.ones((len(ticks),3),dtype=bool), command=command, counterfactual_actions=actions)
    return dict(dt_s=.01, checkpoint_sha256="behavior", lanes=lanes), arrays


class VisionMetricsTests(TestCase):
    def test_descent_edge_clearance_uses_upper_platform_and_preserves_lower_tread_height(self):
        for tread, start in ((.6,.8), (.2,0.)):
            result = foot_metrics(np.array([1,2]), np.array([.7,.9]), np.array([.81,.83]),
                                  .81, .81, 1, .8, tread, start, .002, None)
            self.assertAlmostEqual(result["toe_clearance_at_edge_m"], .82 - max(tread,start))
            self.assertAlmostEqual(result["z_minus_tread_at_x_offset_m"]["0.00"], .82 - tread)
        censored = foot_metrics(np.array([1]), np.array([.7]), np.array([.81]), .81, .81, 1,
                                .8, .6, .8, .002, None)
        self.assertIsNone(censored["toe_clearance_at_edge_m"])

    def test_leading_foot_rear_witness_clears_then_returns_before_impact(self):
        ticks = np.arange(1,6)
        poses = np.zeros((5,2,7))
        poses[...,3] = 1.
        poses[:,1,0] = [.73, .78, .91, .87, .85]
        poses[:,1,2] = [.88, .88, .86, .79, .78]
        poses[:,0,0] = .55
        guard = dict(link="right_ankle_roll_link", normal_w=[1.,0.,0.], point_w=[.8,0.,.78], accepted_tick=5)
        result = departure_strike_motion(guard,ticks,poses,.8,.80,.002,np.array([0,3]),np.array([3,5]))
        np.testing.assert_allclose(result["contact_point_in_ankle_frame_m"], [-.05,0.,0.], atol=1e-12)
        self.assertEqual(result["generating_policy_action_tick"],3)
        self.assertEqual(result["first_preimpact_forward_crossing"]["bracket_ticks"],[2,3])
        self.assertGreater(result["first_preimpact_forward_crossing"]["clearance_m"],0.)
        before = result["last_preimpact"]
        self.assertLess(before["z_from_lip_m"],0.)
        self.assertLess(before["vx_m_s"],0.)
        self.assertGreater(before["striking_minus_other_ankle_x_m"],0.)
        self.assertAlmostEqual(before["vx_m_s"], before["ankle_translation_vx_m_s"] + before["ankle_rotation_contribution_vx_m_s"])
        # Rotating the same local heel point about the ankle also produces horizontal motion.
        a = -.3
        poses[-2,1,3:] = [np.cos(a/2),0.,np.sin(a/2),0.]
        before = departure_strike_motion(guard,ticks,poses,.8,.80,.002,np.array([0]),np.array([5]))["last_preimpact"]
        self.assertNotEqual(before["ankle_rotation_contribution_vx_m_s"],0.)
        self.assertAlmostEqual(before["vx_m_s"], before["ankle_translation_vx_m_s"] + before["ankle_rotation_contribution_vx_m_s"])

    def test_archive_places_first_stable_support_relative_to_terminal_collision(self):
        ticks = np.arange(1, 26)
        loads = np.zeros((len(ticks), 2, 3))
        loads[:, 1, 1] = 40.
        lane = dict(course="down", accepted_ticks=25, outcome="foot_side_collision",
                    support=dict(support_threshold_n=32., forbidden_contact={"accepted_tick":25},
                                 descent_support_times_s=[[None, .040]]))
        result = first_support_timing(lane, ticks, loads, .002)
        self.assertEqual((result["tick"],result["feet"],result["relative_to_terminal_collision"]), (20,["right"],"before"))
        # On an unsafe final tick a twentieth load sample cannot earn ordered support.
        loads[:5,1,1] = 0.
        lane["support"]["descent_support_times_s"] = [[None,None]]
        result = first_support_timing(lane, ticks, loads, .002)
        self.assertIsNone(result["tick"])
        self.assertEqual((result["first_load_window_tick"], result["load_window_relative_to_terminal_collision"]), (25,"same_tick"))
        # A rejected *next* candidate preserves the last previously accepted support tick.
        lane.update(outcome="hardware_limit_exceeded", rejected_candidate={"physics_tick":26})
        lane["support"].update(forbidden_contact=None, descent_support_times_s=[[.050,.050]])
        loads[5:,0,1] = 40.
        result = first_support_timing(lane, ticks, loads, .002)
        self.assertEqual((result["tick"], result["feet"], result["relative_to_terminal_collision"]),
                         (25, ["left","right"], "no_terminal_collision"))
        loads[-1,0,2] = 40.
        with self.assertRaisesRegex(ValueError, "Recorded first support"):
            first_support_timing(lane,ticks,loads,.002)

    def test_archive_censors_no_forward_command_but_accepts_one_at_reset(self):
        ticks = np.arange(1, 73)
        decisions = np.arange(0, 72, 10)
        cmd = np.zeros((len(decisions), 3))
        start, motion, baseline = command_window(decisions, cmd, ticks, 73)
        self.assertIsNone(start)
        self.assertFalse(motion.any())
        self.assertFalse(baseline.any())
        cmd[0, 0] = .5
        start, motion, baseline = command_window(decisions, cmd, ticks, 55)
        self.assertEqual(start, 0)
        np.testing.assert_array_equal(ticks[motion], np.arange(1, 55))
        self.assertFalse(baseline.any())

    def test_simultaneous_top_and_side_in_both_physics_orders_and_old_archives(self):
        # The left foot lands on top while the right foot strikes the front on the same tick.
        names = ("left_ankle_roll_link", "right_ankle_roll_link")
        surface = "iic_tread_1"
        course = SimpleNamespace(up_treads=(surface,), down_treads=(), kind="up")
        env = SimpleNamespace(tick=1368, terrain_sensor_links=names, courses=[course])
        top = (0, 0, surface, np.array([[1939., .94, 0., .20, 0., 0., 1., 0.]]))
        side = (0, 1, surface, np.array([[17., .85, 0., .005, -1., 0., 0., 0.]]))
        for order in ((top, side), (side, top)):
            trace = PhysicsTrace.__new__(PhysicsTrace)
            row = dict(course="up", first_stair_contact=None, first_riser_collision=None)
            trace.rows = [row]
            trace.measure = lambda *args: None
            trace.substep(env, [True], None, None, None, None, None, None, order)
            self.assertEqual(len(row["first_stair_contacts"]), 2)
            self.assertEqual(row["first_stair_contact"]["link"], names[1])
            self.assertEqual(contact_from_manifest(row), row["first_stair_contact"])
            left = next(e for e in row["first_stair_contacts"] if e["kind"] == "top")
            old_row = dict(course="up", first_stair_contact=left, first_riser_collision=row["first_riser_collision"])
            self.assertEqual(contact_from_manifest(old_row)["kind"], "side")
            old_row["first_riser_collision"] = {**row["first_riser_collision"], "tick": 1369}
            self.assertEqual(contact_from_manifest(old_row)["kind"], "top")

    def test_legacy_terminating_collision_must_be_on_a_stair_or_the_downhill_lip(self):
        top = dict(tick=5, kind="top", foot=0, surface="iic_tread_2")
        guard = dict(accepted_tick=5, normal_w=[0., 0., 1.], point_w=[.85, 0., .8], normal_n=12.,
                     link="right_knee_link", surface="iic_approach")
        row = dict(course="down", first_riser_x_m=.85, first_stair_contact=top, terminal_guard=guard)
        self.assertEqual(contact_from_manifest(row), top)
        guard["surface"] = "iic_upper_approach"
        self.assertEqual(contact_from_manifest(row)["kind"], "nonfoot")
        guard["point_w"][0] = .5
        self.assertEqual(contact_from_manifest(row), top)

    def test_contact_exclusion_sustained_lift_and_height(self):
        meta, data = fixture()
        res = analyze([(meta, data)])
        lane = res["lanes"][0]
        self.assertEqual(lane["precontact_stop_tick_exclusive"], 8)
        self.assertEqual(lane["precontact_ticks_after_forward_command"], 6)
        left = lane["feet"]["left"]
        self.assertEqual(left["lift_onset_tick"], 4)
        self.assertAlmostEqual(left["lift_onset_s"], .02)
        self.assertAlmostEqual(left["peak_rise_from_reset_m"], .03)
        self.assertAlmostEqual(left["peak_z_minus_tread_m"], -.02)
        self.assertAlmostEqual(left["z_minus_tread_at_x_offset_m"]["0.00"], -.02)
        self.assertIsNone(lane["feet"]["right"]["lift_onset_tick"])
        for mode, rms in (("masked",.1),("swapped",.2)):
            action = lane["identical_body_counterfactuals"][mode]
            self.assertEqual(action["n_same_body_decisions"],3)
            self.assertAlmostEqual(action["action_rms_difference"],rms)
        data["foot_z"][4:,0,0] = 0.
        data["foot_z"][4:6,0,0] = .03  # only .01 seconds between the samples
        self.assertIsNone(analyze([(meta,data)])["lanes"][0]["feet"]["left"]["lift_onset_tick"])

    def test_pairs_use_same_clock_for_peaks_and_separate_clock_at_same_x(self):
        meta, data = fixture()
        # The masked foot crosses x=.25 at tick 8, after normal's contact but
        # still before masked's own tick-9 contact. The measurement is eligible.
        data["foot_x"][:,1] = np.arange(13)[:,None]*.032
        res = analyze([(meta,data)])
        pair = res["pairs"][0]
        self.assertIsNone(pair["excluded"])
        self.assertEqual(pair["common_stop_tick_exclusive"],8)
        self.assertAlmostEqual(pair["other_minus_normal_by_foot"]["left"]["peak_rise_from_reset_m"], .04)
        self.assertAlmostEqual(pair["other_minus_normal_by_foot"]["left"]["lift_onset_s"], .01)
        self.assertAlmostEqual(pair["other_minus_normal_by_foot"]["left"]["z_minus_tread_at_x_offset_m"]["0.00"],.04)
        blind = res["conditions"][2]
        self.assertEqual(blind["censored"],1)
        self.assertIsNone(blind["side_or_riser_among_classified_first_contacts"]["fraction"])
        self.assertEqual(res["paired_contact_rates"][0]["jointly_classified_first_contacts"],1)
        self.assertEqual(res["paired_contact_rates"][0]["paired_first_side_or_riser_fraction_difference"],-1.)
        self.assertIsNone(res["paired_contact_rates"][1]["paired_first_side_or_riser_fraction_difference"])

    def test_unverified_controls_are_excluded_and_poststop_commands_ignored(self):
        meta, data = fixture()
        del meta["lanes"][1]["initial_state_sha256"]
        self.assertEqual(analyze([(meta,data)])["pairs"][0]["excluded"],"initial_state_unverified")
        meta["lanes"][0]["initial_state"]=[1.,.2]
        meta["lanes"][1]["initial_state"]=[1.+1e-7,.2]
        self.assertIsNone(analyze([(meta,data)])["pairs"][0]["excluded"])
        data["command"][1,1,0]=.49
        self.assertEqual(analyze([(meta,data)])["pairs"][0]["excluded"],"command_mismatch")
        data["command"][1,1,0]=.5
        data["command"][-1,1,0]=0.
        self.assertIsNone(analyze([(meta,data)])["pairs"][0]["excluded"])

    def test_parked_command_at_last_accepted_tick_has_no_shared_physics(self):
        meta, data = fixture()
        meta["lanes"][1].update(end_tick=6, first_stair_contact=None)
        final = data["policy_physics_tick"] == 6
        data["command"][final,1,0] = 0.
        self.assertIsNone(analyze([(meta,data)])["pairs"][0]["excluded"])
        data["command"][data["policy_physics_tick"] == 4,1,0] = 0.
        self.assertEqual(analyze([(meta,data)])["pairs"][0]["excluded"],"command_mismatch")

    def test_settled_baseline_and_native_render_sham(self):
        meta, data = fixture()
        # Drop from a released pose before forward motion; compare to settled
        # height, retaining the absolute height for comparison to the tread.
        data["foot_z"][0,:,0] = .12
        data["foot_z"][1,:,0] = .01
        data["command"][1,:,0] = 0.
        data["foot_z"][2:4,:,0] = .01
        data["sham_actions"] = data["counterfactual_actions"][:,:,0].copy() + .02
        data["policy_active"] = np.ones(data["command"].shape[:2],dtype=bool)
        res = analyze([(meta,data)])
        left = res["lanes"][0]["feet"]["left"]
        self.assertAlmostEqual(left["settled_start_z_m"],.01)
        self.assertAlmostEqual(left["peak_rise_from_reset_m"],-.09)
        self.assertAlmostEqual(left["peak_rise_from_settled_start_m"],.02)
        contrast = res["lanes"][0]["identical_body_counterfactuals"]["native_render_sham"]
        self.assertAlmostEqual(contrast["action_rms_difference"],.02)

    def test_matched_near_far_geometry_and_missing_edge(self):
        near, data = fixture()
        far = copy.deepcopy(near)
        for row in far["lanes"]:
            row.update(distance="far",pair_id="far-05-0",first_riser_x_m=.65)
        result=analyze([(near,data),(far,data)])
        self.assertEqual(len(result["near_far_pairs"]),3)
        pair=result["near_far_pairs"][0]
        self.assertIsNone(pair["excluded"])
        self.assertEqual(pair["far_minus_near_by_foot"]["left"]["peak_rise_from_reset_m"],0.)
        self.assertIsNone(pair["far_minus_near_by_foot"]["left"]["z_minus_tread_at_x_offset_m"]["0.00"])

    def test_zero_opportunity_and_unclassified_contacts_are_distinct(self):
        meta, data = fixture()
        meta["lanes"][0]["first_stair_contact"]={"kind":"unknown","tick":0}
        res=analyze([(meta,data)])
        self.assertEqual(res["lanes"][0]["precontact_ticks_after_forward_command"],0)
        self.assertEqual(res["conditions"][0]["unclassified"],1)
        self.assertEqual(res["conditions"][0]["censored"],0)
        self.assertIsNone(res["lanes"][0]["feet"]["left"]["peak_rise_from_reset_m"])
        meta2=copy.deepcopy(meta)
        meta2["checkpoint_sha256"]="another"
        with self.assertRaisesRegex(ValueError,"one frozen checkpoint"):
            analyze([(meta,data),(meta2,data)])

    def test_descent_takeoff_and_drop_before_lower_tread_contact(self):
        up, data = fixture()
        down = copy.deepcopy(up)
        down_data = copy.deepcopy(data)
        for lane in down["lanes"]:
            lane.update(course="down", start_surface_z_m=.80, first_tread_z_m=.60)
        down_data["foot_z"].fill(.81)
        down_data["foot_z"][5:,0,0] = .77
        down_data["foot_z"][8:,0,0] = .60  # lower tread contact is excluded
        ground = np.ones_like(down_data["foot_z"],dtype=bool)
        ground[4:,0,0] = False
        down_data["foot_grounded"] = ground
        result = analyze([(up,data),(down,down_data)])
        left = next(lane for lane in result["lanes"]
                    if lane["course"]=="down" and lane["mode"]=="normal")["feet"]["left"]
        self.assertAlmostEqual(left["support_loss_onset_s"], .02)
        self.assertAlmostEqual(left["descent_onset_s"], .03)
        self.assertAlmostEqual(left["peak_drop_from_settled_start_m"], .04)
        self.assertAlmostEqual(left["final_precontact_z_above_start_surface_m"], -.03)
        self.assertAlmostEqual(left["lowest_z_minus_tread_m"], .17)
        self.assertEqual({row["course"] for row in result["paired_contact_rates"]}, {"up","down"})
