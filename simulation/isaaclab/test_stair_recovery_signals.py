# Author: Codex (IIC)
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulation.isaaclab.stair_contact_curriculum import BoundedContact
from simulation.isaaclab.stair_course import Contact, Course, CourseTracker
from simulation.isaaclab.stair_critic_context import align_critic_adam, make_stair_critic
from simulation.isaaclab.stair_sensor_trial import ActorSensorTrial, masked_blur, matching_right_depth


class RecoverySignalsTests(unittest.TestCase):
    def test_branch_migration_preserves_adam_steps_and_old_columns(self):
        old = make_stair_critic("cpu")
        opt = torch.optim.Adam(old.parameters())
        old(torch.ones(1,776)).sum().backward()
        opt.step()
        new = make_stair_critic("cpu")
        new.with_context()
        new.load_state_dict(old.state_dict())
        restored = torch.optim.Adam(new.parameters())
        restored.load_state_dict(opt.state_dict())
        align_critic_adam(restored,new)
        a,b=opt.state[old[0].weight],restored.state[new[0].weight]
        torch.testing.assert_close(a["step"],b["step"])
        torch.testing.assert_close(a["exp_avg"],b["exp_avg"][:,:776])
        self.assertEqual(0,torch.count_nonzero(b["exp_avg"][:,776:]))
        new(torch.ones(1,792)).sum().backward()
        restored.step()

    def test_stereo_masks_and_discontinuities(self):
        kernel=torch.tensor([.25,.5,.25],dtype=torch.float64)
        crop=torch.ones(2,5,5)
        crop[0,2,2]=float("nan")
        crop[1]=float("nan")
        image=masked_blur(crop,2.5,kernel)
        self.assertEqual(float(image[0,2,2]),1.)
        self.assertEqual(float(image[1,2,2]),2.5)
        right=torch.tensor([[[.5,.51,2.2]]])
        coords=torch.tensor([[[.75,1.9]]])
        got=matching_right_depth(right,coords)
        torch.testing.assert_close(got,torch.tensor([[[.5025,.51]]]))

    def test_ppo_rng_is_independent_of_sensor_trial(self):
        with patch.dict(os.environ,G1_STAIR_OBS_NOISE="train"):
            z=torch.ones(2,3)
            state=torch.get_rng_state()
            trial=ActorSensorTrial("cpu","train",31001,3)
            u=trial.body(z,z,z,z)
            again=ActorSensorTrial("cpu","train",31001,3).body(z,z,z,z)
            for a,b,limit in zip(u,again,(.2,.05,.01,.5)):
                torch.testing.assert_close(a,b)
                self.assertLessEqual(float((a-z).abs().max()),limit+1e-7)
            self.assertTrue(torch.equal(torch.get_rng_state(),state))
            self.assertFalse(ActorSensorTrial("cpu","eval",31001,3).enabled)

    def test_contact_training_never_awards_strict_finish_after_deferred_edge(self):
        course=Course("up",.05,going_m=.26,safe_finish=True)
        tracker=CourseTracker(course,32.,((0,1),(2,3)))
        tracker.training_contact=BoundedContact()
        pos=np.array([0.,0.,.8])
        feet=np.array([[.1,.1,.04],[0.,-.1,.04]])
        def step(contacts):
            return tracker.step(pos,np.zeros(3),1.,contacts,np.zeros(4),0.,(0.,0.,0.),
                                foot_xyz=feet,heading_forward_x=1.,nonfoot_upward_load_n=0.,nonfoot_impact=None)
        edge=Contact(course.up_treads[0],0,10.,0.,False,normal_w=(.44,0.,.90))
        self.assertIsNone(step([edge])[1])
        with patch.object(tracker,"_finish",return_value="complete"):
            terms,result=step([])
        self.assertEqual(result,"foot_side_collision")
        self.assertLess(terms["unfinished"],0.)
        self.assertEqual(tracker.training_contact.strict_witness["tick"],1)
        guard=BoundedContact()
        self.assertEqual([guard.observe(t,[edge],False,None)[0] for t in (1,2,3)],[True,True,False])
        self.assertFalse(BoundedContact().observe(1,[edge],True,None)[0])
        slip={"accepted_tick":1,"contiguous_path_m":.0091}
        self.assertEqual([guard.observe(t,[],False,slip)[1] for t in (1,2,3)],[True,True,False])
