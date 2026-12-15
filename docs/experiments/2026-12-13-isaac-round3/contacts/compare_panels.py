"""Pair the signed strict evaluation receipts by course geometry and report which failures changed."""
import argparse
from collections import Counter
import json
from pathlib import Path


def compare(control, candidate):
    refs = [json.loads(p.read_bytes()) for p in (control,candidate)]
    if refs[0]["seed"]!=refs[1]["seed"]:
        raise ValueError("Different evaluation seeds")
    terminal = [{r["slot"]:r for r in m["records"]} for m in refs]
    grids = [{(r["course"],r["rise_m"],r["going_m"]):r for r in m["controls"]} for m in refs]
    if set(grids[0])!=set(grids[1]) or len(grids[0])!=50:
        raise ValueError("Missing or mismatched ascending trial geometry")
    by_loss = Counter()
    by_hit = Counter()
    by_support = Counter()
    pairs=[]
    for key,a in grids[0].items():
        b=grids[1][key]
        if a["slot"]!=b["slot"]:
            raise ValueError("Matched geometry was run in a different physical lane")
        entries=[t.get(row["slot"]) for t,row in zip(terminal,(a,b))]
        classes=[r["type"] if r else "other_outcome" for r in entries]
        hit=[row["any_first_stair_collision"] for row in (a,b)]
        supported=[row["stable_first_ascent"] for row in (a,b)]
        by_loss[tuple(classes)]+=1
        by_hit[tuple(hit)]+=1
        by_support[tuple(supported)]+=1
        pairs.append(dict(slot=a["slot"],course=key[0],height_m=key[1],going_m=key[2],outcomes=[a["outcome"],b["outcome"]],
                          ascent_tread1_collision_types=classes,first_contact_collision=hit,first_stable_support=supported))
    def states(counter):
        return [dict(control=x,candidate=y,n=n) for (x,y),n in sorted(counter.items())]
    return dict(seed=refs[0]["seed"],control_receipt_sha256=refs[0]["receipt_sha256"],
                candidate_receipt_sha256=refs[1]["receipt_sha256"],checkpoints=[m["checkpoint_sha256"] for m in refs],
                paired_conditions=50,all_course_safe=[m["safe75"] for m in refs],
                all_course_first_contact_collisions=[m["first_contact_collisions_75"] for m in refs],
                collision_type_pairs=states(by_loss),first_contact_collision_pairs=states(by_hit),
                first_stable_support_pairs=states(by_support),condition_rows=pairs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(compare(args.control,args.candidate),indent=2,allow_nan=False)+"\n")
