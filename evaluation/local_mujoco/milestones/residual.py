"""Depth and joint feedback on an immutable U346 mean. Units are target radians."""
import numpy as np


def adjust(mean, depth, q, cmd, scales, theta, initial_depth=None, age=None):
    if len(theta) not in (10,20,32,42):
        raise ValueError("residual shape")
    # One continuous function of the latest observed depth and joint angles.
    near = np.clip((.65 - float(np.mean(depth))) / .16, 0., 1.)
    result = mean.copy()
    if cmd[0] <= 0:
        return result
    if len(theta)>=32:
        # Slow the approach to ankle limits with a shared bilateral feedback term.
        # On the approach to an open field of view, allow a larger correction.
        space=min(1.,max(0.,(initial_depth-.57)/.13))
        approach=min(1.,max(0.,(initial_depth-.748)/.035))
        entry=max(0.,1.-age/1.6)
        for side in range(2):
            pitch,roll=25+side,27+side
            flex=min(1.,max(0.,(-q[pitch]-.48)/.22))
            extend=min(1.,max(0.,(q[pitch]-.11)/.23))
            tilt=min(1.,max(0.,(abs(q[roll])-.11)/.12))
            guard=.1+.9*space
            result[pitch]+=guard*(theta[20]*flex-theta[21]*extend)/scales[pitch]
            result[roll]-=guard*theta[22]*np.sign(q[roll])*tilt/scales[roll]
            correction=space*(theta[23:26]+flex*theta[26:29]+entry*approach*theta[29:32])
            group=[11+side,23+side,pitch]
            result[group]+=correction/scales[group]
        if len(theta)==42:
            # Additional continuous gain for the shortest approaches. Same weights
            # for both feet. No surface ID, start coordinates, or true level are inputs.
            large=min(1.,max(0.,(initial_depth-.75)/.04))
            first=min(1.,max(0.,(initial_depth-.775)/.016))
            if large>0.:
                for side in range(2):
                    ids=[11+side,23+side,25+side]
                    result[ids]+=(large*theta[32:35]+first*entry*theta[35:38])/scales[ids]
                    roll=27+side
                    result[roll]-=large*theta[38]*np.sign(q[roll])*min(1.,max(0.,(abs(q[roll])-.12)/.1))/scales[roll]
                    result[15+side]+=large*(theta[39]+entry*theta[40])/scales[15+side]
                    result[19+side]+=large*theta[41]/scales[19+side]
    if near == 0:
        return result
    for side in range(2):
        ids = [11+side,23+side,25+side]
        bend = np.clip((q[23+side]-.65)/.6, 0., 1.)
        stance = np.clip((-q[25+side]-.22)/.35,0.,1.)
        offsets = theta[:3] + bend*theta[3:6] + stance*theta[6:9]
        result[ids] += near*np.clip(offsets,-.22,.22)/scales[ids]
    result[2] -= near*theta[9]/scales[2]
    if len(theta)==10:
        return result
    # Transition smoothly between short and longer approaches from the first observation.
    short=np.clip((.531-initial_depth)/.012,0.,1.)
    gain=near*short
    start=max(0.,1.-age/1.5)
    offset=theta[10:15]+start*theta[15:20]
    for axis,val in zip(([15,16],[19,20],[27,28],[5],[8]),offset):
        result[axis]+=gain*val/scales[axis]
    return result
