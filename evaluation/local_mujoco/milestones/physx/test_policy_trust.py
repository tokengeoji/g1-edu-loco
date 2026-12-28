import unittest
import torch
from policy_trust import score,scale_to_budget,weights


class TrustTest(unittest.TestCase):
    def test_feasibility_at_boundary(self):
        self.assertEqual(scale_to_budget(lambda t:t*t,limit=.25),.5)
        self.assertEqual(scale_to_budget(lambda t:t*.1,limit=.2),1.)
        a={'x':torch.tensor([2.,5.])}
        b={'x':torch.tensor([4.,1.])}
        c=weights(a,b,.25)
        self.assertTrue(torch.equal(c['x'],torch.tensor([2.5,4.])))
        self.assertTrue(torch.equal(a['x'],torch.tensor([2.,5.])))

    def test_direction_and_clipping(self):
        a=torch.zeros((4,2),dtype=torch.double)
        b=torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]],dtype=torch.double)
        std=torch.ones(2,dtype=torch.double)
        adv=torch.tensor([1.,1.,-1.,-1.],dtype=torch.double)
        action=torch.tensor([[1.,0.],[0.,0.],[0.,0.],[0.,-1.]],dtype=torch.double)
        res=score(b,std,a,std,action,adv)
        torch.testing.assert_close(res['kl'],adv.abs()*.5)
        self.assertTrue(res['clipped'].bool().all())
        self.assertAlmostEqual(res['objective_delta'][0].item(),.2)
        self.assertAlmostEqual(res['objective_delta'][2].item(),.2)
        self.assertLess(res['objective_delta'][3].item(),-.2)
        self.assertTrue((score(a,std,a,std,action,adv)['objective_delta']==0.).all())

    def test_changing_scale_alone(self):
        a=torch.zeros((4,2),dtype=torch.double)
        sd=torch.ones(2,dtype=torch.double)
        z=score(a,2*sd,a,sd,a,torch.zeros(4,dtype=torch.double))
        expected=2*torch.log(sd[0]*2)-.75
        torch.testing.assert_close(z['kl'],expected.expand(4))
