"""Command projection at the issue clock, with the original position and motor limits."""
import numpy as np


def constrain(target,q,dq,lower,upper,kp,kd,effort):
    # Independent half-widths in the local training observation model.
    headroom=effort-kp*.01-kd*.5
    if np.any(kp<=0.) or np.any(kd<0.) or np.any(headroom<=0.) or np.any(upper<lower):
        raise ValueError("Invalid PD gains or limits")
    low=q+(kd*dq-headroom)/kp
    high=q+(kd*dq+headroom)/kp
    no_overlap=(low>upper)|(high<lower)
    # Projection onto position last also gives the nearest legal position for an empty overlap.
    issued=np.clip(np.clip(target,low,high),lower,upper)
    if not np.isfinite(issued).all():
        raise ValueError("Invalid projected position")
    return issued,no_overlap
