"""Smooth target correction near ankle limits, using the actor's own observed q and qdot."""
import numpy as np
def predict(action,q,qd,scale,params,initial,age):
    lead,gp,gr,pad,project=params[:5]
    short=min(1.,max(0.,(initial-.789)/.003))
    launch=min(1.,max(0.,(.78-age)/.45))
    if short*launch>0.:
        for i,delta in zip((11,23,25,15,19,27),params[5:11]):
            if delta!=0.:
                action[i:i+2]+=short*launch*delta/scale[i:i+2]
    # See model action order. The ankles have identical physical and actor signs.
    weight=min(1.,max(0.,(initial-.57)/.13))
    if weight==0.:
        return action
    lo=np.array([-.87267,-.87267,-.2618,-.2618])
    hi=np.array([.5236,.5236,.2618,.2618])
    df=q[25:]+lead*qd[25:]
    space=np.array([pad,pad,.4*pad,.4*pad])
    corr=(np.clip(df,lo+space,hi-space)-df)*[gp,gp,gr,gr]
    action[25:]+=weight*np.clip(corr,-.35,.35)/scale[25:]
    if len(params)==13:
        # Only damp targets that drive the ankle farther toward the predicted limit.
        margin,cap=params[11:13]
        value=action[27:].astype(np.float64)*scale[27:]
        sense=q[27:]+.020*qd[27:]
        k=weight*np.clip((abs(sense)-(.2618-margin))/.012,0.,1.)
        value-=k*np.sign(sense)*np.maximum(0.,np.sign(sense)*value-cap)
        action[27:]=value/scale[27:]
    return action
