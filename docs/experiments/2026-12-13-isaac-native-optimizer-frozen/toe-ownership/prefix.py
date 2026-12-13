"""Check common measured input/physics up to a lane's first altered guard before attributing outcomes."""
import json
import numpy as np

def data(path):
    m=json.loads(path.read_bytes())
    with np.load(path.parent/m["dataset"]["path"],allow_pickle=False) as z:
        names=("action_slot action_episode_tick action_body_history action_depth_history_sha256 action_raw_action "
               "action_command action_requested_command physics_slot physics_accepted_tick physics_q physics_torso_pose").split()
        return m,{n:z[n] for n in names}

def compare_before(control,candidate,witness):
    a,x=data(control);b,y=data(candidate);out=[]
    for slot,lane in enumerate(witness["lanes"]):
        t=lane["first_changed_tick"]
        au=x["action_slot"]==slot; bu=y["action_slot"]==slot
        ap=x["physics_slot"]==slot; bp=y["physics_slot"]==slot
        def first(k,is_physics=False):
            ma,mb=(ap,bp) if is_physics else (au,bu)
            u,v=x[k][ma],y[k][mb]; n=min(len(u),len(v))
            clocks=x["physics_accepted_tick" if is_physics else "action_episode_tick"][ma][:n]
            np.testing.assert_array_equal(clocks,y["physics_accepted_tick" if is_physics else "action_episode_tick"][mb][:n])
            differences=np.any(u[:n].reshape(n,-1)!=v[:n].reshape(n,-1),axis=1)
            return int(clocks[np.flatnonzero(differences)[0]]) if differences.any() else None
        fields={k:first(k,k.startswith("physics_")) for k in ("action_body_history","action_raw_action","action_command",
                  "action_depth_history_sha256","action_requested_command","physics_q","physics_torso_pose")}
        exact=bool(t is not None and all(fields[k] is None or fields[k]>t for k in
                           ("physics_q","physics_torso_pose","action_depth_history_sha256"))
                     and fields["action_requested_command"] is None
                     and all(fields[k]==t for k in ("action_body_history","action_raw_action","action_command")))
        out.append(dict(slot=slot,first_candidate_intervention_tick=t,earliest_difference=fields,before_command_change_exact=exact,
                        control_safe=a["lanes"][slot]["success"],candidate_safe=b["lanes"][slot]["success"]))
    return out
