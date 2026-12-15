# Author: Codex (IIC)
"""Counterexamples to first-edge rewards and exact PPO action attribution."""
from unittest import TestCase

import numpy as np
import torch

from simulation.isaaclab.stair_first_step_credit import first_riser_deficit, first_step_credit
from simulation.isaaclab.stair_official_reward_ab import actor_trace_batch
from simulation.isaaclab.stair_safe_step_train import assign_rewards
from simulation.policy.training_prep.ppo_rollout import stair_gae


def physical_case():
    n = 45
    ticks = np.arange(1,n+1)
    foot = np.zeros((n,2,7))
    foot[:,:,3]=1.
    foot[:,0,0] = np.linspace(-.1,.2,n)
    foot[:,0,2] = .22
    forces = np.zeros((n,2,4,3))
    forces[20:,0,1,:2] = 100.
    course=dict(kind="up",spawn_floor_z_m=0.,geometry=dict(start_x_m=0.,riser_height_m=.2))
    return [course,ticks,foot,forces,["iic_approach","iic_tread_1","iic_tread_2","iic_upper_approach"],
            50.,np.zeros((2,3))]


class FirstStepRewardTests(TestCase):
    def test_ordered_clean_landing_pays_once_and_saturates(self):
        args=physical_case()
        event=first_step_credit(*args)
        self.assertEqual(event["credit_tick"],40)
        self.assertAlmostEqual(event["bonus"],2/3)
        args[2][:,0,2]=.6
        self.assertEqual(first_step_credit(*args)["bonus"],1.)

    def test_no_payout_for_hover_highstep_skip_short_load_or_fast_slip(self):
        for hazard in ("hover","in_place","skip","brief","slip","side","wrong_foot"):
            args=physical_case()
            foot= args[2]
            forces=args[3]
            if hazard=="hover": forces.fill(0)
            if hazard=="in_place": foot[:,0,0]=-.05
            if hazard=="skip": forces[6,1,2,:2]=80.
            if hazard=="brief": forces[39:]=0.
            if hazard=="slip": forces[20:,0,1,2]=25.
            if hazard=="side": forces[15,0,1,0]=90.
            if hazard=="wrong_foot": forces[:,1,1]=forces[:,0,1].copy(); forces[:,0,1]=0
            with self.subTest(hazard=hazard):
                self.assertEqual(first_step_credit(*args)["bonus"],0)

    def test_contact_dependent_foot_lift_and_declared_guard_are_excluded(self):
        args=physical_case()
        args[2][:20,0,0]=-.05
        self.assertFalse(first_step_credit(*args)["bonus"])
        args=physical_case()
        guard=np.zeros(len(args[1]),dtype=bool)
        guard[39]=True
        self.assertFalse(first_step_credit(*args,forbidden=guard)["bonus"])

    def test_descending_toe_must_clear_upper_lip(self):
        args=physical_case()
        args[0].update(kind="down",spawn_floor_z_m=.80)
        args[2][:,0,2]=.72
        self.assertFalse(first_step_credit(*args)["bonus"])
        args[2][:,0,2]=.83
        self.assertAlmostEqual(first_step_credit(*args)["bonus"],1.)
        args[3][18,1,3,0]=55.
        self.assertFalse(first_step_credit(*args)["bonus"])

    def test_guarded_advantage_reconstruction_and_exact_reward_tick_mapping(self):
        reward=torch.tensor([[0.,0.],[0.,-1.]])
        value=torch.tensor([[.1,.2],[.3,.4]])
        next_value=torch.tensor([[.3,.4],[0.,0.]])
        term=torch.tensor([[False,False],[True,True]])
        valid=torch.ones_like(term)
        adv,ret=stair_gae(reward,value,next_value,term,valid)
        data=dict(reward=reward.flatten(),value=value.flatten(),next_value=next_value.flatten(),
                  terminal=term.flatten(),advantage=adv.flatten(),returns=ret.flatten(),
                  slot=torch.tensor([0,1,0,1]),episode_tick=torch.tensor([0,0,10,10]),
                  accepted_tick=torch.tensor([10,10,19,20]))
        events=[dict(slot=0,bonus=.8,credit_tick=11),dict(slot=1,bonus=0.)]
        control=assign_rewards(data,events,False)
        treatment=assign_rewards(data,events,True)
        torch.testing.assert_close(control["reward"],data["reward"])
        torch.testing.assert_close(treatment["reward"]-control["reward"],torch.tensor([0.,0.,.8,0.]))
        self.assertEqual(treatment["advantage"][1],control["advantage"][1])
        self.assertGreater(treatment["advantage"][0],control["advantage"][0])

    def test_actual_first_front_strike_requires_advance_and_precontact_toe_deficit(self):
        cfg,ticks,foot,_,names,_,local=physical_case()
        tick=13
        foot[:,0,2]=.11
        points=np.array([[100.,0.,0.,.11,-1.,0.,0.,0.]])
        def run():
            return first_riser_deficit(cfg,ticks,foot,local,names,
                np.array([tick]),np.array([0]),np.array([1]),points)
        event=run()
        self.assertEqual(event["credit_tick"],13)
        self.assertEqual(event["precontact_tick"],12)
        self.assertAlmostEqual(event["reward_delta"],-.45)
        foot[12:,0,2]=.50  # impact/post-impact reaction cannot change the penalty
        self.assertAlmostEqual(run()["reward_delta"],-.45)
        points[0,4:7]=[0.,0.,1.]
        self.assertEqual(run()["reward_delta"],0)
        points[0,4:7]=[-1.,0.,0.]
        foot[:,0,0]=-.02  # a static toe receives no incentive or penalty
        self.assertEqual(run()["reward_delta"],0)

    def test_actor_trace_preserves_critic_target_and_separates_unequal_lanes(self):
        batch = dict(slot=torch.tensor([1, 0, 0]), episode_tick=torch.tensor([0, 0, 10]),
                     reward=torch.tensor([3., 0., -2.]), value=torch.zeros(3), next_value=torch.zeros(3),
                     terminal=torch.tensor([True, False, True]),
                     advantage=torch.tensor([3., -1.90, -2.]), returns=torch.tensor([3., -1.90, -2.]))
        changed = actor_trace_batch(batch, 2, .99)
        torch.testing.assert_close(changed["advantage"], torch.tensor([3., -1.98, -2.]))
        for key in batch.keys() - {"advantage"}:
            self.assertIs(changed[key], batch[key])
        with self.assertRaises(AssertionError):
            actor_trace_batch(dict(batch, returns=torch.zeros(3)), 2, .99)
