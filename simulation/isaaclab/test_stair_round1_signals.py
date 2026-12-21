"""Composed profiles and a real-policy-tick training response window."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from simulation.isaaclab.stair_contact_curriculum import install_training_contact
from simulation.isaaclab.stair_course import Contact, Course, CourseTracker, PHYSICS_DT, POLICY_STEPS, strict_course_report_valid
from simulation.isaaclab.stair_dense_signals import CLEARANCE, SPEED, DenseSignal, dense_profile, edge_table
from simulation.isaaclab.stair_domain import PROFILES, StairDomain, domain_profile, sample
from simulation.isaaclab.stair_signal_config import reward_profile


def tracker():
    return CourseTracker(Course("up",.05,going_m=.26,safe_finish=True),300./9.81,((0,1),(2,3)))


def step(t, contacts=(), *, upright=1., pos=(0.,0.,.8), nonfoot=None):
    return t.step(np.array(pos),np.zeros(3),upright,contacts,np.zeros(4),0.,(0.,0.,0.),
                  foot_xyz=np.array([[.1,.1,.04],[0.,-.1,.04]]),heading_forward_x=1.,
                  nonfoot_upward_load_n=0.,nonfoot_impact=nonfoot)


def edge(t, n=10., nz=.90):
    return Contact(t.course.up_treads[0],0,n,0.,False,normal_w=(np.sqrt(1.-nz*nz),0.,nz))


def issue(t, *, tick=None, start=None):
    # Same issued-target guard callback as the native vector collector, without starting PhysX.
    current = t.tick if tick is None else tick
    t.training_contact.issued(current if start is None else start, current_tick=current)


@pytest.mark.parametrize("first",range(1,POLICY_STEPS+1))
def test_contact_response_covers_actual_issued_action_in_every_policy_phase(first):
    t=tracker()
    install_training_contact(t,"bounded-contact-v2",100)
    guard=t.training_contact
    weak=edge(t)
    charged,command_ticks=[],[]
    for tick in range(1,first+guard.window_ticks+1):
        if (tick-1)%POLICY_STEPS==0:
            issue(t)
            if tick-1>=first:
                command_ticks.append(tick-1)
        # Alternate different event phases; no reset/extension while the strict witness persists.
        physical=[weak] if tick>=first and (tick-first)%3!=1 else []
        with patch.object(t,"_finish",return_value="complete" if tick>=first else None):
            terms,outcome=step(t,physical)
        if "contact_response_s" in terms:
            assert terms["contact_response_s"] == -guard.cost_per_s * PHYSICS_DT
            assert terms["approach"]==terms["platform"]==terms["support"]==terms["finish"]==0.
            charged.append(tick)
        if tick<first+guard.window_ticks:
            assert outcome is None
    assert charged==list(range(first,first+20))
    assert outcome=="foot_side_collision"
    assert t.report()["strict_first_contact_violation"]==dict(tick=first,cause=outcome)
    assert t.report()["response_policy_action_ticks"]==[i for i in command_ticks if i<first+20]
    assert len(guard.issued_ticks)>=1 and not strict_course_report_valid(t.report(),expected_rule_id=t.course.gait_rule_id)


def test_restored_hold_is_not_a_new_policy_action_and_no_cross_episode_state():
    t=tracker()
    install_training_contact(t,"bounded-contact-v2",100)
    assert step(t,[edge(t)])[1] is None
    issue(t,tick=3,start=0)
    assert t.training_contact.issued_ticks==[]
    fresh=tracker()
    install_training_contact(fresh,"bounded-contact-v2",100)
    assert fresh.training_contact.start is None and fresh.training_contact.strict_witness is None
    strict=tracker()
    assert step(strict,[edge(strict)])[1]=="foot_side_collision"
    short=tracker()
    install_training_contact(short,"bounded-contact-v2",19)
    assert step(short,[edge(short)])[1]=="foot_side_collision"


def test_severe_contact_and_hard_hazards_preempt_at_intermediate_ticks():
    events=[
        (lambda t:dict(contacts=[edge(t,n=60.)]),"foot_side_collision"),
        (lambda t:dict(contacts=[edge(t,nz=.3)]),"foot_side_collision"),
        (lambda t:dict(contacts=[edge(t)],nonfoot=dict(normal_n=2.,link="shin",surface="iic_tread_1")),"body_collision"),
        (lambda t:dict(pos=(0.,2.,.8)),"course_exit"),(lambda t:dict(pos=(0.,0.,.1)),"fall"),
        (lambda t:dict(upright=.65),"loss_of_balance"),
    ]
    for bad,reason in events:
        t=tracker()
        install_training_contact(t,"bounded-contact-v2",80)
        assert step(t,[edge(t)])[1] is None
        assert step(t,**bad(t))[1]==reason
        assert t.report()["outcome"]==reason
    t=tracker()
    install_training_contact(t,"bounded-contact-v2",80)
    assert step(t,[edge(t)])[1] is None
    assert t.terminate("hardware_limit_exceeded")["hazard"]<0
    assert t.report()["outcome"]=="hardware_limit_exceeded"


def test_loaded_slip_latch_and_actual_current_path_escalation():
    t=tracker()
    install_training_contact(t,"bounded-contact-v2",90)
    def top(foot,speed):
        return Contact(t.course.approach_name,foot,120.,speed,True)
    for tick in range(1,32):
        if (tick-1)%POLICY_STEPS==0:issue(t)
        terms,outcome=step(t,[top(0,.1)])
        if tick<11:assert "contact_response_s" not in terms
        elif tick<31:assert terms["contact_response_s"]<0
    assert outcome=="loaded_foot_slip" and t.training_contact.issued_ticks==[20,30]
    t=tracker()
    install_training_contact(t,"bounded-contact-v2",90)
    for _ in range(11):assert step(t,[top(0,.1)])[1] is None
    # The original held witness was only 2.2 mm on the left; now the other foot slides 12 mm.
    assert step(t,[top(1,6.)])[1]=="loaded_foot_slip"
    assert t.slip.witness["contiguous_path_m"]==pytest.approx(.0022)


def test_combined_reward_dense_terms_are_selectable_and_individually_recorded(monkeypatch):
    monkeypatch.setenv("G1_STAIR_REWARD_PROFILE","deadline-v1, all-support-ankle-v1")
    monkeypatch.setenv("G1_STAIR_DENSE_PROFILE",f"{SPEED},{CLEARANCE}")
    assert reward_profile()=="all-support-ankle-v1,deadline-v1"
    t=tracker()
    c=Contact(t.course.up_treads[2],0,200.,0.,True)
    t.ankle_indices=np.array([[0,1],[2,3]])
    terms,_=t.step((0.,0.,.8),np.zeros(3),1.,[c],np.ones(4),0.,(0.,0.,0.),
                   foot_xyz=np.zeros((2,3)),heading_forward_x=1.,nonfoot_upward_load_n=0.,nonfoot_impact=None)
    assert terms["support_ankle_risk_s"]<0 and t.terminate("deadline")["hazard"]<0
    assert t.course.metadata()["reward_profile"]==reward_profile()
    assert dense_profile()==f"{CLEARANCE},{SPEED}"
    spheres=np.tile(np.array([[-.05,0.,-.03,.005]]*2+[[.14,0.,-.03,.005]]*3),(2,1,1))
    before=np.zeros((1,2,7)); before[...,0]=.68;before[...,2]=.035;before[...,3]=1.
    after=before.copy();after[:,0,0]+=.01
    args=(before,after,np.array([[0.,200.]]),np.array([30.]),np.array([0.]),np.array([[.5,0.,0.]]))
    e=edge_table([t.course])
    dense=DenseSignal(dense_profile(),e,spheres)
    costs=dense.cost_terms(*args)
    assert set(costs)=={SPEED,CLEARANCE}
    for name in costs:
        np.testing.assert_equal(costs[name],DenseSignal(name,e,spheres).costs(*args))
        assert costs[name][0]<0.
    np.testing.assert_equal(dense.costs(*args),costs[SPEED]+costs[CLEARANCE])
    for name,env,read,default in [("deadline-v1","G1_STAIR_REWARD_PROFILE",reward_profile,"legacy"),
                                  (SPEED,"G1_STAIR_DENSE_PROFILE",dense_profile,"off"),
                                  ("entry-pose-v1","G1_STAIR_DOMAIN_PROFILE",domain_profile,"off")]:
        for invalid in ("",f"{name},",f"{name},{name}",f"{default},{name}","typo"):
            monkeypatch.setenv(env,invalid)
            with pytest.raises(ValueError): read()


def test_domain_composition_preserves_standalone_samples_and_restores_training_state(monkeypatch):
    combo="entry-pose-v1,pd-gains-v1,link-mass-v1"
    monkeypatch.setenv("G1_STAIR_DOMAIN_PROFILE",combo)
    assert domain_profile()=="link-mass-v1,pd-gains-v1,entry-pose-v1"
    rows=sample(",".join(PROFILES[1:]),75,24,2,3)
    for name in PROFILES[1:]:
        for combined,single in zip(rows,sample(name,75,24,2,3),strict=True):
            assert all(combined[k]==v for k,v in single.items())
    class View:
        def __init__(self):
            self.mass=torch.ones((2,3)); self.inertia=torch.ones((2,3,9)); self.com=torch.ones((2,3,7))
        def get_coms(self):return self.com
        def get_masses(self):return self.mass
        def get_inertias(self):return self.inertia
        def set_masses(self,mass,indices):self.mass=mass
        def set_inertias(self,inertia,indices):self.inertia=inertia
    env=SimpleNamespace(view=View(),indices=torch.arange(2),count=2,device="cpu",robot=SimpleNamespace(body_names=["a","b","c"]),
                        joints=SimpleNamespace(kp=torch.ones(29),kd=torch.ones(29),names=list(map(str,range(29)))))
    domain=StairDomain(env,combo,[])
    nominal=[dict(x_m=.2,y_m=0.,yaw_rad=0.)]*2
    offsets,training=domain.reset((75,24),nominal)
    assert training["profile"]==domain_profile()
    assert {"link_mass_kg","explicit_kp","explicit_kd"}.issubset(training["readback"])
    assert offsets!=nominal
    torch.testing.assert_close(env.view.mass,torch.tensor([d["link_mass_scale"] for d in rows]))
    restored,receipt=domain.reset(None,nominal)
    assert restored==nominal and receipt["profile"]=="nominal" and not domain.pushes
    torch.testing.assert_close(env.view.mass,torch.ones(2,3));torch.testing.assert_close(env.joints.kp,torch.ones(29))
    assert domain.reset(None,nominal)==(nominal,None)
    assert domain.reset((75,24),nominal)[0]==offsets


def test_sampled_validation_and_deterministic_evaluation_reset_training_signals(monkeypatch):
    from simulation.isaaclab.stair_vector_collect import collect_vector_rollout, evaluate_vector_rollout
    from simulation.isaaclab.stair_contact_curriculum import ContactResponse

    monkeypatch.setenv("G1_STAIR_DENSE_PROFILE", SPEED)
    monkeypatch.setenv("G1_STAIR_TRAIN_CONTACT", "bounded-contact-v2")
    courses = [Course("up", .05, going_m=.26, safe_finish=True), Course("down", .20, going_m=.30, safe_finish=True)]
    class AtPolicyReset(Exception):
        pass

    class Scene:
        def reset(self, **kwargs):
            self.trackers = [CourseTracker(c, 300. / 9.81, ((0, 1), (2, 3))) for c in self.courses]
            self.reset_metadata = {}
            self.response_guards = []
            self.dense_signal = None

    class Policy:
        def configure_trial(self, stage, seed, rollout):
            self.configured = (stage, seed, rollout)

        def reset(self):
            raise AtPolicyReset

    env, policy, net = Scene(), Policy(), torch.nn.Identity()
    env.device, env.courses, env.camera = "cpu", courses, SimpleNamespace(reset=lambda: None)
    def sampled(**kwargs):
        with pytest.raises(AtPolicyReset):
            collect_vector_rollout(env, courses, 10, None, torch.zeros(29), net, policy, **kwargs)

    sampled(training_identity=(1, 7))
    guards = [g for _, g in env.response_guards]
    assert [i for i, _ in env.response_guards] == [0, 1] and guards[0] is not guards[1]
    assert all(isinstance(g, ContactResponse) for g in guards)
    assert env.reset_metadata["dense_training_profile"] == SPEED
    assert policy.configured == ("train", 1, 7)
    sampled()
    assert all(t.training_contact is None for t in env.trackers)
    assert not env.response_guards and env.dense_signal is None and not env.reset_metadata
    assert policy.configured == ("eval", 0, 0)
    sampled(training_identity=(1, 8))
    with pytest.raises(AtPolicyReset):
        evaluate_vector_rollout(env, courses, net, policy)
    assert all(t.training_contact is None for t in env.trackers)
    assert not env.response_guards and env.dense_signal is None and not env.reset_metadata
    assert policy.configured == ("eval", 0, 0) and net.training


def test_strict_parent_can_resume_only_the_checked_course_hash(monkeypatch):
    from hashlib import sha256
    from pathlib import Path
    from simulation.isaaclab import stair_course
    from simulation.isaaclab.stair_resume_contract import (INTEGRATED, PRE_INTEGRATION, ROUND1, STABLE_SUPPORT_OPT_IN,
                                                            compatible_resume_course)
    from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID
    monkeypatch.setenv("G1_STAIR_TRAIN_CONTACT", "strict")
    monkeypatch.setenv("G1_STAIR_REWARD_PROFILE", "legacy")
    monkeypatch.setenv("G1_STAIR_DISCOUNT", "1")
    checked = sha256(Path(stair_course.__file__).read_bytes()).hexdigest()
    assert checked == STABLE_SUPPORT_OPT_IN
    for parent in (PRE_INTEGRATION, INTEGRATED, ROUND1):
        assert compatible_resume_course(parent, checked, MATERIAL_GAIT_RULE_ID)
        assert not compatible_resume_course(parent, "f" * 64, MATERIAL_GAIT_RULE_ID)
    monkeypatch.setenv("G1_STAIR_TRAIN_CONTACT", "bounded-contact-v2")
    assert not compatible_resume_course(PRE_INTEGRATION, checked, MATERIAL_GAIT_RULE_ID)


@pytest.mark.parametrize("case", ["single", "another_brush", "body_and_foot", "initial_body", "exit"])
def test_raw_first_contact_with_buffered_or_preempting_terminal(case, tmp_path):
    import hashlib
    import json
    from simulation.isaaclab.stair_contacts import FOOT_NAMES
    from simulation.isaaclab.stair_first_contact import analyze

    t = tracker()
    install_training_contact(t, "bounded-contact-v2", 80)
    names = list(t.course.surface_names)
    links = [*FOOT_NAMES, "right_knee_link"]
    records = []
    outcome = None
    for tick in range(1, 30):
        if (tick - 1) % POLICY_STEPS == 0:
            issue(t)
        brush = tick == 2 or (tick == 6 and case in ("another_brush", "body_and_foot"))
        contacts = []
        body = None
        if brush:
            normal = (.435889894, 0., .9)
            foot = 0 if tick == 2 else 1
            surface = t.course.up_treads[foot]
            point = (.85 + .26 * foot, 0., .05)
            contacts = [Contact(surface, foot, 10., 0., False, point, normal, 0.)]
            records.append((tick, foot, names.index(surface), [10., *point, *normal, 0.]))
        if (tick == 6 and case == "body_and_foot") or (tick == 2 and case == "initial_body"):
            surface = t.course.up_treads[1]
            body = dict(link=links[2], surface=surface, normal_n=3., point_w=[1.1, .1, .1],
                        normal_w=[1., 0., 0.], separation_m=0.)
            records.append((tick, 2, names.index(surface), [3., *body["point_w"], *body["normal_w"], 0.]))
        pos = (0., 2. if case == "exit" and tick == 6 else 0., .8)
        _, outcome = step(t, contacts, pos=pos, nonfoot=body)
        if outcome is not None:
            break
    if case in ("single", "another_brush"):
        assert (tick, outcome) == (22, "foot_side_collision")
    elif case == "initial_body":
        assert (tick, outcome) == (2, "body_collision")
    else:
        assert (tick, outcome) == (6, "body_collision" if case == "body_and_foot" else "course_exit")
    sup = t.report()
    assert sup["forbidden_contact"]["accepted_tick"] == (6 if case in ("body_and_foot", "another_brush") else 2)
    raw = tmp_path / "raw.npz"
    np.savez(raw, contact_slot=np.zeros(len(records), dtype=int), contact_accepted_tick=[r[0] for r in records],
             contact_sensor_id=[r[1] for r in records], contact_surface_id=[r[2] for r in records],
             contact_points=[r[3] for r in records])
    lane = dict(slot=0, course=t.course.kind, accepted_ticks=t.tick, course_geometry=t.course.metadata(),
                outcome=outcome, support=sup)
    receipt = dict(dataset=dict(path=raw.name, sha256=hashlib.sha256(raw.read_bytes()).hexdigest()),
                   policy_mode="ppo_sample", surface_names=names, terrain_sensor_links=links, lanes=[lane])
    receipt_file = tmp_path / "receipt.json"
    def score():
        receipt_file.write_text(json.dumps(receipt))
        return analyze(receipt_file)[0]
    row = score()
    assert row["first_stair_contact_tick"] == 2 and row["collision_on_first_stair_contact"] == 1
    if case in ("body_and_foot", "initial_body"):
        nested = sup["forbidden_contact"]["simultaneous_body_contact"]
        nested["normal_n"] += 1.
        with pytest.raises(ValueError, match="absent"):
            score()
        nested["normal_n"] -= 1.
    receipt["policy_mode"] = "deterministic_mean"
    with pytest.raises(ValueError, match="fixed-policy"):
        score()
    if case == "single":
        sup.pop("training_contact_profile")
        with pytest.raises(ValueError, match="Terminal contact tick"):
            score()
