"""Axis reflection, affine actor targets, model gradients and durable v4 optimizer migration."""
from copy import deepcopy
import math
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn

from simulation.isaaclab.stair_policy import OBS_WIDTHS, _contract_rows
from simulation.isaaclab.stair_ppo_optimizer import (
    MODE, PREVIOUS_SPLIT_MODE, SYMMETRY_MODE, SYMMETRY_SCALE_LR, SYMMETRY_LOG_STD_CHANGE,
    bound_log_std, restore_ppo_optimizer, split_official_optimizer,
)
from simulation.isaaclab.stair_ppo_recovery_trial import split_historical_optimizer
from simulation.isaaclab.stair_symmetry import MIRROR, StairMirror, configured_symmetry, mirror_settings
from simulation.isaaclab.stair_train import ppo_update
from simulation.isaaclab.test_stair_ppo_optimizer import fixture


class NativeShapePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(8, 4)
        self.actor = nn.Sequential(nn.Linear(12, 29))

    def forward(self, body, depth):
        return self.actor(torch.cat((body[:, :8], self.encoder(depth[:, :, 5, 3])), dim=-1))


class MirrorTests(TestCase):
    def setUp(self):
        torch.manual_seed(320)
        self.rows = _contract_rows()
        self.m = StairMirror(self.rows, "cpu", torch.float64)

    def test_all_real_joint_families_and_asymmetric_release_targets(self):
        rows = sorted(self.rows.values(), key=lambda r: int(r["actor_index"]))
        name = [r["item"] for r in rows]
        for i, r in enumerate(rows):
            pair = name[int(self.m.index[i])]
            self.assertEqual(pair, r["item"].replace("left_", "right_") if r["item"].startswith("left_")
                             else r["item"].replace("right_", "left_"))
            positive = any(t in r["item"] for t in ("pitch", "knee", "elbow"))
            self.assertEqual(float(self.m.velocity_sign[i]), 1. if positive else -1.)
        # An asymmetric offset and amplitude in the right arm exercise the affine terms
        # hidden by the symmetrical defaults of the released asset.
        changed = deepcopy(self.rows)
        changed["right_shoulder_roll_joint"].update(q_default_mj_rad="-.1", action_scale_rad=".17")
        m = StairMirror(changed, "cpu", torch.float64)
        action = torch.linspace(-1., 1., 29, dtype=torch.float64)
        transformed = m.action(action)
        torch.testing.assert_close(m.action(transformed), action, atol=1e-12, rtol=0)
        src, dest = name.index("left_shoulder_roll_joint"), name.index("right_shoulder_roll_joint")
        source_q = .2 + float(rows[src]["action_scale_rad"])*action[src]
        self.assertAlmostEqual(float(-.1+.17*transformed[dest]), -float(source_q))
        self.assertNotEqual(float(m.action_offset[dest]), 0.)
        # Relative position and previous raw targets use different units and offsets.
        body = torch.zeros(1, 768, dtype=torch.float64)
        mirrored, _ = m.observation(body, torch.zeros(1, 8, 18, 32, dtype=torch.float64))
        terms = [a.reshape(8, w) for a, w in zip(mirrored.split([8*w for w in OBS_WIDTHS],1),OBS_WIDTHS)]
        self.assertAlmostEqual(float(terms[3][4,dest]), -.1)
        self.assertAlmostEqual(float(terms[5][4,dest]), -.1/.17)

    def test_term_major_body_and_depth_keep_phase_and_mirror_twice(self):
        terms = [torch.randn(2, 8, n, dtype=torch.float64) for n in OBS_WIDTHS]
        body = torch.cat([a.flatten(1) for a in terms], 1)
        depth = torch.arange(2*8*18*32).reshape(2,8,18,32)
        b, d = self.m.observation(body, depth)
        new = [p.reshape(2,8,n) for p,n in zip(b.split([8*n for n in OBS_WIDTHS], 1), OBS_WIDTHS)]
        for index, coeff in enumerate(([-1,1,-1], [1,-1,1], [1,-1,-1])):
            torch.testing.assert_close(new[index], terms[index]*torch.tensor(coeff), rtol=0, atol=0)
        for i in range(8):
            torch.testing.assert_close(new[5][:,i], self.m.action(terms[5][:,i]))
            self.assertTrue(torch.equal(d[:,i,:,0],depth[:,i,:,-1]))
        b2,d2 = self.m.observation(b,d)
        torch.testing.assert_close(b2,body,rtol=0,atol=1e-14)
        self.assertTrue(torch.equal(d2,depth))

    def test_mirror_loss_has_no_reference_or_scale_gradient_and_zero_for_equivariance(self):
        net = NativeShapePolicy()
        b,d = torch.randn(4,768),torch.randn(4,8,18,32)
        sigma = torch.full((29,),math.log(.05),requires_grad=True)
        m = StairMirror(self.rows, "cpu", torch.float32)
        mb,md = m.observation(b,d)
        reference = m.action(net(mb,md).detach()).requires_grad_()
        normalized, raw = m.mean_loss(net,b,d,reference,sigma)
        self.assertEqual(float(normalized),0.)
        normalized.backward()
        self.assertIsNone(reference.grad)
        self.assertIsNone(sigma.grad)
        self.assertTrue(all(torch.count_nonzero(p.grad)==0 for p in net.parameters()))

    def test_all_layouts_migrate_to_v4_without_losing_moments_and_reject_changed_profile(self):
        for layout in ("single", "double", PREVIOUS_SPLIT_MODE, MODE):
            n,c,s,opt = fixture()
            for p in [*n.parameters(),*c.parameters(),s]:
                p.grad = torch.ones_like(p)
            opt.step()
            if layout == "double":
                split_historical_optimizer(opt,n,c,s,fresh=False)
            elif layout in (PREVIOUS_SPLIT_MODE, MODE):
                split_official_optimizer(opt,n,c,s,fresh=False)
                opt.param_groups[0].update(schedule=layout,warmup_remaining=1)
                opt.param_groups[2]["lr"]=.001 if layout==PREVIOUS_SPLIT_MODE else 3e-4
            initial = {p:deepcopy(state) for p,state in opt.state.items()}
            restore_ppo_optimizer(opt,deepcopy(opt.state_dict()),n,c,s)
            split_official_optimizer(opt,n,c,s,fresh=False,mode=SYMMETRY_MODE,symmetry_profile=MIRROR)
            self.assertEqual(opt.param_groups[0]["warmup_remaining"],1 if layout in (PREVIOUS_SPLIT_MODE,MODE) else 3)
            self.assertEqual(opt.param_groups[2]["lr"],SYMMETRY_SCALE_LR)
            restore_ppo_optimizer(opt,deepcopy(opt.state_dict()),n,c,s)
            self.assertEqual(opt.param_groups[0]["symmetry_profile"],MIRROR)
            for p,state in initial.items():
                for key,v in state.items():
                    self.assertTrue(torch.equal(v,opt.state[p][key]))
            with self.assertRaises(ValueError):
                split_official_optimizer(opt,n,c,s,fresh=False,mode=SYMMETRY_MODE,symmetry_profile="off")
            broken=deepcopy(opt.state_dict())
            broken["param_groups"][2]["lr"]=2.51e-4
            with self.assertRaises(ValueError):
                restore_ppo_optimizer(opt,broken,n,c,s)

    def test_actual_ppo_mean_gradient_and_critic_only_warmup(self):
        n,c,s=NativeShapePolicy(),nn.Sequential(nn.Linear(4,1)),nn.Parameter(torch.full((29,),math.log(.05)))
        opt=torch.optim.Adam([*n.parameters(),*c.parameters(),s],lr=1e-5)
        split_official_optimizer(opt,n,c,s,fresh=False,mode=SYMMETRY_MODE,symmetry_profile=MIRROR)
        b,d,ci = torch.randn(18,768),torch.randn(18,8,18,32),torch.randn(18,4)
        from simulation.policy.training_prep.ppo_rollout import raw_action_distribution
        with torch.no_grad():
            dist=raw_action_distribution(n(b,d),s)
            act=dist.sample()
            batch=dict(body_history=b,depth_history=d,critic_input=ci,raw_action=act,old_log_prob=dist.log_prob(act),
                       advantage=torch.zeros(18),returns=torch.randn(18),value=c(ci).flatten())
        initial=[p.clone().detach() for p in [*n.parameters(),s]]
        warm=ppo_update(n,c,s,opt,batch)
        self.assertEqual(warm["symmetry_evaluated_rows"],0)
        self.assertIsNone(warm["symmetry_raw_mse"])
        self.assertTrue(all(torch.equal(p,q) for p,q in zip([*n.parameters(),s],initial)))
        opt.param_groups[0]["warmup_remaining"]=0
        with patch("simulation.isaaclab.stair_train.ENTROPY_COEFFICIENT",0.):
            stats=ppo_update(n,c,s,opt,batch)
        self.assertGreater(stats["max_actor_head_change"],0.)
        self.assertFalse(torch.equal(n.encoder.weight,initial[0]))
        self.assertTrue(torch.equal(s,initial[-1]))
        self.assertLessEqual(stats["post_update_exact_kl"],.01)
        self.assertEqual(stats["symmetry_evaluated_rows"],18*5)
        self.assertAlmostEqual(stats["symmetry_normalized_mse"]*.05**2, stats["symmetry_raw_mse"],places=5)
        baseline=s.detach().clone()
        for sign in (-1.,1.):
            trial=baseline+sign
            bound_log_std(trial,baseline,SYMMETRY_LOG_STD_CHANGE)
            self.assertTrue(torch.allclose((trial-baseline).abs(),torch.full_like(s,.005),atol=2e-7))

    def test_manifest_and_environment_must_agree(self):
        with patch.dict("os.environ",{"G1_STAIR_SYMMETRY_PROFILE":MIRROR}):
            with self.assertRaises(ValueError):
                configured_symmetry({"hyperparameters":{}})
            self.assertEqual(configured_symmetry({"hyperparameters":{"symmetry_profile":MIRROR,
                                              "symmetry_loss":mirror_settings(MIRROR)}}),MIRROR)
