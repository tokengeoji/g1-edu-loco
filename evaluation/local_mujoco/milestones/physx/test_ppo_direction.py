"""Small exact cases for local PPO direction attribution."""
import unittest

import numpy as np
from ppo_contacts import ordered


class Contacts(unittest.TestCase):
    def test_different_feet_are_not_continuous_support(self):
        a = np.zeros((9,2,10,2))
        a[:4,:,0,0] = 35.
        a[4:,0,0,1] = 35.
        a[4:,1,0,0] = 35.
        args = (a,np.full((9,2),100.),np.ones((9,2),bool),np.zeros((9,2),int))
        self.assertEqual(ordered(*args,True),[(7,0,1),(7,1,1)])
        self.assertEqual(ordered(*args),[(7,1,1)])

    def test_termination_restarts_order_and_resets_duration(self):
        a = np.zeros((16,2,10,2))
        a[:,:,0,0] = 35.
        end = np.zeros((16,2),int)
        end[7] = [2,5]
        event = ordered(a,np.full((16,2),100.),np.ones((16,2),bool),end)
        self.assertEqual(event,[(7,1,1),(15,0,1),(15,1,1)])

    def test_advantage_normalization(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        import torch
        from ppo_direction import normalize, standard
        a = torch.tensor([1.,9.,7.,11.])
        m = {'up':torch.tensor([True,False,True,False]),'down':torch.tensor([False,True,False,True])}
        torch.testing.assert_close(normalize(a,m,False),standard(a))
        torch.testing.assert_close(normalize(a,m,True),torch.tensor([-1.,-1.,1.,1.]))
        torch.testing.assert_close(a,torch.tensor([1.,9.,7.,11.]))
        with self.assertRaises(AssertionError):
            normalize(a,dict(up=m['up'],down=m['up']),True)
