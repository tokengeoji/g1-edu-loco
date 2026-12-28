"""Checks of local PPO continuity independent of either simulator."""
import unittest
import torch
from local_adapt import Episodes
from adapt_archive import weight_digest
from observed_feedback import ObservedFeedback


class TestContinuity(unittest.TestCase):
    def test_partial_and_terminal(self):
        cut = Episodes(2)
        def batch(rewards,reasons,ages,ends):
            return dict(zip(('reward','reason','episode_tick','terminal_tick'),
                            (torch.tensor(row) for row in (rewards,reasons,ages,ends))))
        a = cut.finish(batch([1.,2.,3.,4.],[0,2,0,0],[0,0,4,0],[0,2,0,0]))
        b = cut.finish(batch([5.,6.],[5,3],[8,4],[12,5]))
        self.assertEqual([(r['lane'],r['number'],r['reason'],r['reward'],r['ticks']) for r in a+b],
                         [(1,1,2,2.,2),(0,1,5,9.,12),(1,2,3,10.,5)])

    def test_unmarked_reset(self):
        cut = Episodes(1)
        data = {key:torch.tensor([x]) for key,x in dict(reward=1.,reason=0,episode_tick=0,terminal_tick=0).items()}
        cut.finish(data)
        with self.assertRaises(AssertionError):
            cut.finish(data)

    def test_weight_hash(self):
        a,b = torch.tensor([1.,2.]),torch.tensor([2.,1.])
        h = weight_digest({'a':a,'b':b})
        self.assertEqual(h,weight_digest({'b':b,'a':a}))
        self.assertNotEqual(h,weight_digest({'a':b,'b':a}))
        self.assertNotEqual(h,weight_digest({'a':a.double(),'b':b}))

    def test_history_under_permutation(self):
        class Base(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.actor = torch.nn.Sequential(torch.nn.Linear(29,29))

            def forward(self,x,depth):
                return self.actor(x[:,:29])

        class Correction(torch.nn.Module):
            def forward(self,x,q,context,dq):
                return x+context[:,1:2].float()+context[:,3:4].float()+q.float()

        net = ObservedFeedback.__new__(ObservedFeedback)
        torch.nn.Module.__init__(net)
        net.backbone = Base()
        net.feedback = Correction()
        net.nominal = torch.zeros(29,dtype=torch.double)
        net.first = net.ticks = None
        net.history = []
        body = torch.zeros((4,2,768))
        body[1:,:,-1] = 1.
        body[1:,:,69] = .5
        body[2,1,-1] = body[2,1,69] = 0.
        depth = torch.arange(8.).view(4,2,1,1,1)
        means = torch.cat([net(x,d) for x,d in zip(body,depth)])
        memory = net.take(4)
        self.assertEqual(memory[:,0].tolist(),[0,1,0,1,0,5,0,5])
        self.assertEqual(memory[:,1].tolist(),[0,0,0,0,1,0,2,0])
        order = torch.tensor([3,6,1,0,5,7,2,4])
        out = net(torch.cat((body.flatten(0,1),memory),1)[order],depth.flatten(0,1)[order])
        torch.testing.assert_close(out,means[order],atol=1.e-6,rtol=0.)
        out.sum().backward()
        self.assertIs(net.actor,net.backbone.actor)
        self.assertGreater(float(net.actor[-1].bias.grad.norm()),0.)
        self.assertFalse(net.history)


if __name__=='__main__':
    unittest.main()
