"""Symmetric residual on an immutable U346 mean. Units are target radians."""
import numpy as np


def adjust(mean, depth, q, cmd, scales, theta):
    # One continuous function of the latest observed depth and joint angles.
    near = np.clip((.65 - float(np.mean(depth))) / .16, 0., 1.)
    result = mean.copy()
    if cmd[0] <= 0 or near == 0:
        return result
    for side in range(2):
        ids = [11+side,23+side,25+side]
        bend = np.clip((q[23+side]-.65)/.6, 0., 1.)
        stance = np.clip((-q[25+side]-.22)/.35,0.,1.)
        offsets = theta[:3] + bend*theta[3:6] + stance*theta[6:9]
        result[ids] += near*np.clip(offsets,-.22,.22)/scales[ids]
    result[2] -= near*theta[9]/scales[2]
    return result
