"""Guard boundaries and reward eligibility on the actual 500 Hz tracker."""
from unittest.mock import patch

import numpy as np
import pytest

from simulation.isaaclab.stair_contact_curriculum import FirstAscentLipResponse, install_training_contact
from simulation.isaaclab.stair_course import Contact, Course, CourseTracker, POLICY_STEPS, SUPPORT_STEPS
from simulation.isaaclab.stair_dense_signals import CLEARANCE, PLACEMENT, DenseSignal, dense_profile
from simulation.isaaclab.stair_first_landing import FirstTreadPlacement, MAX_BONUS
from simulation.isaaclab.test_stair_round1_signals import issue, step


def make_tracker(kind="up"):
    return CourseTracker(Course(kind, .1, going_m=.26, safe_finish=True), 30., ((0, 1), (2, 3)))


def lip(tracker, nz=.9, *, force=10., offset=0., surface=None):
    course = tracker.course
    return Contact(surface or "iic_tread_1", 0, force, 0., False,
                   (course.truth["start_x_m"] + offset, 0., course.spawn_floor_z + course.rise_m),
                   (-np.sqrt(1 - nz*nz), 0., nz))


@pytest.mark.parametrize("nz", [.8, .9, .9498])
def test_first_lip_allows_two_new_commands_but_keeps_strict_failure(nz):
    t = make_tracker()
    install_training_contact(t, FirstAscentLipResponse.mode, 100)
    for tick in range(1, 24):
        if (tick - 1) % POLICY_STEPS == 0:
            issue(t)
        with patch.object(t, "_finish", return_value="complete" if tick >= 3 else None):
            reward, reason = step(t, [lip(t, nz)] if tick == 3 else [])
        if 3 <= tick < 23:
            assert reward["contact_response_s"] < 0. and reward["finish"] == 0. and reason is None
    assert reason == "foot_side_collision"
    report = t.report()
    assert report["strict_first_contact_violation"] == {"tick": 3, "cause": reason}
    assert report["response_deferred_ticks"] == 20 and report["response_policy_action_ticks"] == [10, 20]
    assert report["forbidden_contact"]["accepted_tick"] == 3


@pytest.mark.parametrize("kind,nz,force,offset,surface", [
    ("up", 0., 5., 0., None), ("up", .79, 5., 0., None), ("up", .9, 500., 0., None),
    ("up", .9, 5., .02, None), ("up", .9, 5., 0., "iic_tread_2"), ("down", .9, 5., 0., None),
])
def test_front_walls_hard_impacts_and_other_edges_stay_strict(kind, nz, force, offset, surface):
    t = make_tracker(kind)
    install_training_contact(t, FirstAscentLipResponse.mode, 100)
    assert step(t, [lip(t, nz, force=force, offset=offset, surface=surface)])[1] == "foot_side_collision"
    assert t.training_contact.start is None


def test_loaded_slip_interrupts_lip_window_immediately_and_strict_mode_ends_at_lip():
    t = make_tracker()
    assert step(t, [lip(t)])[1] == "foot_side_collision"
    t = make_tracker()
    install_training_contact(t, FirstAscentLipResponse.mode, 100)
    assert step(t, [lip(t)])[1] is None
    t.slip.witness = {"accepted_tick": 2, "contiguous_path_m": .0091}
    assert step(t)[1] == "loaded_foot_slip"


def placement_trial(positions, *, forbidden=False, skipped=False, kind="up"):
    t = make_tracker(kind)
    # Box corners extend farther than the heel sphere. The whole sole has x extents [-.05, .15].
    shapes = [[(np.diag([.1, .02, .005]), np.array([.05, 0., 0.]), 1., False),
               (np.eye(3), np.array([-.04, .02, 0.]), .005, True)]] * 2
    placement = FirstTreadPlacement([t.course], shapes)
    pose = np.zeros((2, 7))
    pose[:, 3] = 1.
    records = []
    for i, x in enumerate(positions):
        pose[0, 0] = t.course.truth["start_x_m"] + x
        top = Contact("iic_tread_2" if i == 0 and skipped else "iic_tread_1", 0, 100., 0., True)
        if forbidden and i == 1:
            t.forbidden_contact = {"tick": 1}
        step(t, [top])
        records.append(placement.reward(0, t, pose, [top]))
    return np.array(records)


def test_only_new_clean_ordered_deep_placement_once_with_both_ends_inside():
    n = SUPPORT_STEPS
    exact = placement_trial([.075] * (n + 5))
    np.testing.assert_array_equal(np.flatnonzero(exact), [n - 1])
    assert exact.sum() == MAX_BONUS
    assert placement_trial([.0575] * n).sum() == pytest.approx(MAX_BONUS/2)
    assert not placement_trial([.049] * n).any()  # heel overhang
    assert not placement_trial([.12] * n).any()  # toe overhang at next riser
    assert not placement_trial([.049] + [.075] * (n+2)).any()  # sliding into reward after contact
    assert not placement_trial([.075] * (n-1)).any()
    assert not placement_trial([.075] * (n+1), skipped=True).any()
    assert not placement_trial([.075] * n, forbidden=True).any()
    assert not placement_trial([.075] * n, kind="down").any()


def test_placement_can_be_composed_with_swing_clearance(monkeypatch):
    monkeypatch.setenv("G1_STAIR_DENSE_PROFILE", f"{PLACEMENT},{CLEARANCE}")
    assert dense_profile() == f"{CLEARANCE},{PLACEMENT}"
    with pytest.raises(ValueError, match="shapes"):
        DenseSignal(PLACEMENT)

def test_impulse_budget_sums_ticks_points_and_feet_across_gaps():
    t = make_tracker()
    install_training_contact(t, FirstAscentLipResponse.mode, 100)
    point = lip(t, nz=.8, force=100.)  # 60 N lateral <=> .12 N s per accepted tick
    second = Contact(point.surface, 1, point.normal_n, point.slip_m_s, point.is_top, point.point_w, point.normal_w)
    assert step(t, [point, second])[1] is None
    assert t.training_contact.side_impulse_ns == pytest.approx(.24)
    assert step(t)[1] is None
    assert step(t, [second])[1] is None
    assert step(t, [point])[1] == "foot_side_collision"
    assert t.training_contact.side_impulse_ns == pytest.approx(.48)
    assert t.training_contact.start == 1

    exact = make_tracker()
    install_training_contact(exact, FirstAscentLipResponse.mode, 100)
    assert exact.training_contact.over_side_budget(200.)
    assert exact.training_contact.side_impulse_ns == .4


def test_same_lip_after_first_support_is_eligible_but_second_level_and_body_end_immediately():
    t = make_tracker()
    install_training_contact(t, FirstAscentLipResponse.mode, 100)
    t.up.levels = 1
    assert t.training_contact.eligible_side(lip(t))
    t.up.levels = 2
    assert not t.training_contact.eligible_side(lip(t))
    t.up.levels = 0
    assert step(t, [lip(t)])[1] is None
    body = dict(link="left_knee_link", surface=t.course.up_treads[0], normal_n=3.,
                normal_w=[-1., 0., 0.], point_w=[.85, .1, .04], separation_m=0.)
    assert step(t, [lip(t)], nonfoot=body)[1] == "body_collision"
