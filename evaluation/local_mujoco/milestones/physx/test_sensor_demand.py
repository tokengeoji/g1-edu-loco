import unittest
import torch
from sensor_demand import controller,envelope,summarize


class PDEnvelope(unittest.TestCase):
    def hw(self):
        return controller(dict(actor_indices=[1,0],order_physx=['B','A'],
            actor_to_physx_sign=[-1.,1.],position_lower_rad=[-.5,-1.],
            position_upper_rad=[1.5,.9],q_default_rad=[-.25,0.],
            kp_nm_per_rad=[10.,20.],kd_nm_per_rad_s=[1.,2.],
            action_scale_rad=[.25,.5],max_motor_torque_nm=[4.,10.]))

    def test_order_sign_and_scale(self):
        h=self.hw()
        self.assertEqual(h['names'],['A','B'])
        self.assertEqual(h['nominal'].tolist(),[0.,.25])
        self.assertEqual(h['lo'].tolist(),[-1.,-1.5])
        self.assertEqual(h['hi'].tolist(),[.9,.5])

    def test_both_ends_of_position_uncertainty(self):
        h=self.hw()
        q=torch.tensor([[0.,-.3]],dtype=torch.double)
        v=torch.tensor([[1.,.5]],dtype=torch.double)
        mu=torch.tensor([[-1.,1.]],dtype=torch.double)
        raw,shift,bad=envelope(h,q,v,mu,.01)
        self.assertFalse(bad.any())
        self.assertEqual(raw[0,0].item(),-12.)
        self.assertAlmostEqual(raw[0,1].item(),7.5)
        self.assertAlmostEqual(shift[0,0].item(),.11)
        self.assertAlmostEqual(shift[0,1].item(),-.36)
        for sign in (-1.,1.):
            norm=(raw+(shift+sign*.01)*h['kp']).abs()
            self.assertTrue((norm<=h['cap']+1e-12).all())

    def test_no_feasible_set_is_reported(self):
        q=torch.zeros((1,2),dtype=torch.double)
        v=torch.tensor([[65.,0.]],dtype=torch.double)
        h=self.hw()
        r=summarize(h,q,v,q,torch.tensor([True]),.01)
        self.assertEqual(r['infeasible']['axes'],{'A':1})
        self.assertEqual(r['certain']['axes'],{'A':1})

    def test_velocity_noise_contributes_to_the_request(self):
        h=self.hw()
        q=torch.zeros((1,2),dtype=torch.double)
        v=torch.zeros_like(q)
        mu=torch.tensor([[.95,0.]],dtype=torch.double)
        nominal=summarize(h,q,v,mu,torch.tensor([True]),.01)
        perturbed=summarize(h,q,v,mu,torch.tensor([True]),.01,.5)
        self.assertEqual(nominal['possible']['rows'],0)
        self.assertEqual(perturbed['possible']['axes'],{'A':1})
        self.assertAlmostEqual(perturbed['max_shift_rad'],.035)
