import unittest
import numpy as np
import torch
from anchor_probe import project_reference


class ReferenceBounds(unittest.TestCase):
    def test_mapping_and_identity(self):
        idx=np.roll(np.arange(29),7)
        sign=np.where(np.arange(29)%2==0,-1.,1.)
        scale=np.linspace(.07,.65,29)
        q=np.linspace(-.3,.6,29)
        lo,hi=q-.13,q+.22
        x=torch.tensor([[-10.]*29,[.02]*29,[10.]*29],dtype=torch.float32)
        saved=x.clone()
        y=project_reference(x,idx,q,scale,sign,lo,hi)
        self.assertTrue(torch.equal(saved,x))
        self.assertTrue(torch.equal(y[1],x[1]))
        self.assertTrue(torch.equal(y,project_reference(y,idx,q,scale,sign,lo,hi)))
        for i,j in enumerate(idx):
            for r in range(len(x)):
                raw=q[i]+float(x[r,j])*scale[i]*sign[i]
                target=q[i]+float(y[r,j])*scale[i]*sign[i]
                self.assertAlmostEqual(target,min(hi[i],max(lo[i],raw)),places=6)

    def test_reject_invalid_mapping(self):
        x=torch.zeros((1,29))
        zero=np.zeros(29)
        one=np.ones(29)
        with self.assertRaises(AssertionError):
            project_reference(x,zero.astype(int),zero,one,one,-one,one)
