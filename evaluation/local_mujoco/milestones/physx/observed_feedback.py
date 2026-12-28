"""Replay previously learned U346 feedback with only the Actor's noisy sensors and command history."""
from pathlib import Path
import json

import torch

from export_residual import prepare, digest_file


class ObservedFeedback(torch.nn.Module):
    def __init__(self,actor,folder):
        super().__init__()
        folder = Path(folder)
        self.backbone = actor
        self.feedback,_,recipe,path = prepare(folder)
        record = json.loads((path/'feedback.json').read_text())
        assert recipe['base']==record['base_sha256']=='8cb6d411c41db75a2263ee070162842b734aed4044499f8f46648480d06cbc34'
        assert digest_file(path/'residual.json')==record['recipe_sha256']
        assert digest_file(path/'feedback.onnx')==record['feedback_sha256']
        hw = json.loads((folder/'after1/hardware.json').read_text())
        order = torch.tensor(hw['actor_indices']).argsort()
        default = torch.tensor(hw['q_default_rad'])*torch.tensor(hw['actor_to_physx_sign'])
        self.register_buffer('nominal',default[order].double())
        self.digest = record['feedback_sha256']
        self.first = None
        self.ticks = None
        self.history = []

    @property
    def actor(self):
        # The native PPO diagnostics compare the last linear head before and after a step.
        return self.backbone.actor

    def forward(self,body,depth):
        signal = body[:,:768]
        if body.shape[1]==768:
            # Exactly zero previous actions are the native history initializer.
            start = (signal[:,-29:]==0).all(1)
            if self.first is None:
                assert start.all()
                self.first = body.new_zeros(len(signal))
                self.ticks = torch.zeros_like(start,dtype=torch.long)
            self.first = torch.where(start,depth[:,-1].mean((1,2)),self.first)
            moving = signal[:,69]>0
            self.ticks = torch.where(moving,self.ticks+1,0)
            memory = torch.stack((self.first,(self.ticks-1).clamp_min(0)),1)
            self.history.append(memory)
        else:
            assert body.shape[1]==770
            memory = body[:,768:]
        # Both the feedback and the backbone use the same observed positions.
        context = torch.stack((depth[:,-1].mean((1,2)),memory[:,0],
                               signal[:,69],memory[:,1].double()*.02),dim=1)
        q = self.nominal+signal[:,275:304].double()
        dq = signal[:,507:536].double()/.05
        return self.feedback(self.backbone(signal,depth),q,context,dq)

    def take(self,steps):
        assert len(self.history)==steps
        state = torch.stack(self.history).flatten(0,1)
        self.history.clear()
        return state
