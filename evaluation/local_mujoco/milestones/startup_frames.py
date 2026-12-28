"""Startup statistic for a frozen feedback comparison. The depth encoder input is unmodified."""
import math
import statistics


class FirstThree:
    def __init__(self):
        self.samples=[]

    def update(self,timestamp,depth_mean,command):
        if len(self.samples)<3:
            if command>0.:
                raise ValueError('Not enough distinct samples during standing')
            t,v=float(timestamp),float(depth_mean)
            if not math.isfinite(t) or not 0.<=v<=1.:
                raise ValueError('Invalid startup sample')
            if self.samples and t<self.samples[-1][0]:
                raise ValueError('Startup camera timestamp regressed')
            if not self.samples or t>self.samples[-1][0]:
                self.samples.append((t,v))
        return statistics.median(v for _,v in self.samples)
