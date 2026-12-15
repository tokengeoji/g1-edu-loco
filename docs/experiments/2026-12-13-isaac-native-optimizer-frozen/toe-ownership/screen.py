"""Apply the preregistered safety gate for the conditional second frozen seed."""
from simulation.isaaclab.stair_course import HAZARDS

def holdout_decision(report):
    control=report["control"]
    candidate=report["ablation"]
    witness=report["native_candidate_replay"]["counts"]
    reasons=[]
    x,y=control["overall"],candidate["overall"]
    if y["safe"]<=x["safe"]:
        reasons.append("no strict safe-finish gain")
    if y["reached"]<x["reached"]:
        reasons.append("fewer encounters")
    if y["first_collision"]>x["first_collision"] or y["first_collision"]*x["reached"]>x["first_collision"]*y["reached"]:
        reasons.append("increased first collisions per attempt or encounter")
    if not witness.get("changed",0) or witness.get("unsafe_witness",0) or witness.get("low_airborne_within_issued_interval",0):
        reasons.append("no measured command change or an airborne/near-lip witness")
    if witness.get("new_owner_contact_free",0)!=witness.get("changed",0):
        reasons.append("airborne alternate unverified")
    for course in ("up","down","continuous"):
        old,new=control["by_course"][course],candidate["by_course"][course]
        if new["first_collision"]>old["first_collision"]:
            reasons.append(f"{course} first collisions increased")
        for hazard in sorted(HAZARDS|{"incomplete_ascent","incomplete_descent","incomplete_upper_crossing"}):
            if new["outcomes"].get(hazard,0)>old["outcomes"].get(hazard,0):
                reasons.append(f"{course} {hazard} increased")
    gains=[r for r in report["prefix_alignment"] if not r["control_safe"] and r["candidate_safe"]]
    if not any(r["before_command_change_exact"] for r in gains):
        reasons.append("no gained safe lane was identical until the measured guard change")
    return dict(eligible=not reasons,reasons=reasons,
                control_safe=x["safe"],candidate_safe=y["safe"],mechanical_hazards=list(sorted(HAZARDS)))
