# Author: Codex (IIC)
"""Grade sealed first-encounter results for the fixed-grid history and plateau watcher."""
SCORE_KIND = "safe-ordered-first-contact-progress-v2"
COUNTS = ("first_stair_contact_observed", "collision_on_first_stair_contact",
          "first_stair_contact_later_treads_only", "collision_on_first_stair_contact_later_treads_only",
          "ordered_first_support_clear", "ordered_levels")


def add_ordered_support(lane, legacy, contact):
    if lane["slot"] != contact["slot"]:
        raise ValueError("Contact and ordered support belong to different environments")
    support = lane["support"]
    ordered = support["descent_levels"] if lane["course"] == "down" else support["ascent_levels"]
    clear = (ordered > 0 and contact["first_stair_contact_observed"] and
             not (legacy["first_surface_or_lip_collision"] or contact["collision_on_first_stair_contact"]
                  or contact["first_stair_contact_later_treads_only"]))
    return dict(**contact, ordered_first_support_clear=int(clear),
                ordered_levels=support["ascent_levels"] + support["descent_levels"])


def review_history(records, prior, review_interval=25):
    """Replay validated native panels so schema migration cannot reset best or duplicate alerts."""
    best = None
    last_gain = None
    last_update = -1
    for measures in records:
        update = measures["ppo_update"]
        if update <= last_update or measures["trials"] != 75:
            raise ValueError("Incomplete or unordered fixed-evaluation history")
        score = [measures["safe_complete"], measures["ordered_first_support_clear"], measures["ordered_levels"]]
        if best is None or score > best:
            best, last_gain = score, update
        last_update = update
    if best is None:
        raise ValueError("Empty fixed-evaluation history")
    last_review = prior.get("last_review_update", last_gain)
    alert = last_update - max(last_gain, last_review) >= review_interval
    return dict(update=last_update, sha256=measures["checkpoint_sha256"], score_kind=SCORE_KIND,
                score=score, primary=measures, best=best, last_improved_update=last_gain,
                last_review_update=last_update if alert else last_review), alert
