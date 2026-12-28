"""Straight-ahead yaw feedback using only signals already inside the Actor history."""
import torch


class Heading:
    def __init__(self, actor):
        self.actor = actor
        self.previous = None
        self.history = None
        self.yaw = None
        self.log = []

    def __call__(self, body, depth):
        # The 8-frame input is term-major: gyro, projected gravity, command.
        gyro = body[:,21:24]*4.
        g = body[:,45:48]
        moving = body[:,69]>0.
        g = g/g.norm(dim=-1,keepdim=True)
        den = g[:,1:].square().sum(-1)
        if not (torch.isfinite(gyro).all() and (den>.01).all() and (body[:,70:72]==0).all()):
            raise ValueError('invalid IMU or external steering command')
        rate = -(g[:,1:]*gyro[:,1:]).sum(-1)/den
        if self.previous is None:
            self.previous = torch.zeros_like(moving)
            self.yaw = torch.zeros_like(rate)
            self.rate = torch.zeros_like(rate)
            self.history = body.new_zeros(len(body),8)
        # The existing stationary prefix clears the filter independently in each lane.
        angle = self.yaw+.01*(rate+self.rate)
        self.yaw = torch.where(moving & self.previous,angle,0.)
        self.rate,self.previous = rate,moving
        command = (-2.*torch.atan2(torch.sin(self.yaw),torch.cos(self.yaw))).clamp(-1.,1.)
        self.history = torch.cat((self.history[:,1:],command[:,None]),dim=1)
        self.history[~moving] = 0.
        internal = body.clone()
        internal[:,50:72:3] = self.history
        self.log.append(torch.stack((self.yaw,command),dim=-1))
        return self.actor(internal,depth)

    def take(self, steps):
        if len(self.log)!=steps:
            raise RuntimeError('expected one filter step per actor decision')
        result = torch.stack(self.log).flatten(0,1)
        self.log.clear()
        return result
