from copy import deepcopy

from screen import holdout_decision

def sample():
    outcomes={"foot_side_collision":10,"loaded_foot_slip":6}
    course=dict(trials=25,safe=1,reached=13,first_collision=9,outcomes=outcomes)
    a=dict(overall=deepcopy(course),by_course={k:deepcopy(course) for k in ("up","down","continuous")})
    b=deepcopy(a);b["overall"]["safe"]=2
    return dict(control=a,ablation=b,native_candidate_replay={"counts":{"changed":2,"new_owner_contact_free":2}},
                prefix_alignment=[{"candidate_safe":True,"control_safe":False,"before_command_change_exact":True}])

def test_second_seed_requires_attributable_gain():
    x=sample();assert holdout_decision(x)["eligible"]
    x["ablation"]["overall"]["safe"]=1;assert not holdout_decision(x)["eligible"]
    x=sample();x["prefix_alignment"][0]["before_command_change_exact"]=False
    assert not holdout_decision(x)["eligible"]

def test_first_collision_rates_and_mechanical_hazards():
    x=sample();x["ablation"]["overall"]["reached"]-=1;assert not holdout_decision(x)["eligible"]
    x=sample();x["ablation"]["by_course"]["up"]["outcomes"]["loaded_foot_slip"]+=1
    assert not holdout_decision(x)["eligible"]
    x=sample();x["native_candidate_replay"]["counts"]["low_airborne_within_issued_interval"]=1
    assert not holdout_decision(x)["eligible"]
