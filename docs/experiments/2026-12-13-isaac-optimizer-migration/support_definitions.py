# Author: Codex (IIC)
"""Compare reaching 40 ms of raw ordered support with the native first-support clear finish filter."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import time

from simulation.isaaclab.stair_contact_progress import add_ordered_support
from simulation.isaaclab.stair_first_contact import analyze


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def score(src,counts):
    receipt=Path(src["receipt"])
    assert sha(receipt)==src["receipt_sha256"]
    rec=read(receipt)
    panel=read(src["native_panel"])
    assert sha(src["native_panel"])==src["native_panel_sha256"]
    nominal=src["request_protocol"]=="operator-clock-v1"
    contacts=analyze(receipt)
    summary={k:Counter(attempts=0,stable_first=0,stable_second=0,ordered_first_support_clear=0) for k in ("all","up","down","continuous")}
    differences=[]
    for l,c in zip(rec["lanes"],contacts,strict=True):
        kind=l["course"]; sup=l["support"]; i=l["slot"]
        first_two=(sup["descent_support_times_s"] if kind=="down" else sup["ascent_support_times_s"])[:2]
        stages=[any(t is not None for t in row) and not c["first_stair_contact_later_treads_only"] for row in first_two]
        guard=sup.get("forbidden_contact")
        surface=guard["surface"] if guard else None
        lip=bool(guard and kind=="down" and surface=="iic_upper_approach" and abs(guard["point_w"][0]-l["course_geometry"]["geometry"]["start_x_m"])<=.02)
        terminal_first=bool(guard and (surface=="iic_tread_1" or lip))
        native=add_ordered_support(l,{"first_surface_or_lip_collision":int(terminal_first)},c)
        clean=bool(native["ordered_first_support_clear"])
        if nominal:
            assert panel["conditions"][i]["first_surface_or_lip_collision"]==terminal_first
            assert panel["conditions"][i]["ordered_first_support_clear"]==clean
        else:
            assert panel["cells"][i]["first_stable"]==stages[0]
        for key in ("all",kind):
            summary[key].update(attempts=1,stable_first=int(stages[0]),stable_second=int(stages[1]),
                                ordered_first_support_clear=int(clean))
        if stages[0]!=clean:
            differences.append(dict(slot=i,course=kind,rise_m=l["rise_m"],going_m=l["going_m"],
                first_contact_tick=c["first_stair_contact_tick"],first_contact_surfaces=c["first_stair_surfaces"],
                hit_at_first_contact=c["collision_on_first_stair_contact"],first_support_s_left_right=first_two[0],
                second_support_s_left_right=first_two[1], terminal=l["outcome"],terminal_tick=l["accepted_ticks"],
                terminal_surface=surface,terminal_link=guard["link"] if guard else None,guard_point_w=guard["point_w"] if guard else None,
                ordered_first_support_clear=int(clean),stable_first=int(stages[0])))
    for k,v in counts.items():
        assert all(summary[k][m]==v[m] for m in ("attempts","stable_first","stable_second"))
    return dict(receipt_sha256=src["receipt_sha256"],by_course=summary,metric_disagreements=differences)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    metrics={"stable_first":"First tread reached 40 ms ordered load/slip support before the terminal; initial contact must not skip ahead.",
             "stable_second":"Second tread reached 40 ms ordered opposite-foot support after first support; excludes initially skipped first tread.",
             "ordered_first_support_clear":"Native fixed-grid flag. In addition to first support it requires first stair contact and rejects first-contact collision or terminal first-tread/descending entry-lip collision, including later collisions after valid support.",
             "scope":"For v3, first_stable is the published native curriculum metric; ordered_first_support_clear is a cross-grade using the native nominal formula."}
    result=dict(metrics=metrics,phases={"nominal":{},"v3":{}})
    while True:
        source=read(args.source)
        complete=True
        for phase,section in source["phases"].items():
            for arm in ("before","after"):
                if arm not in section:
                    complete=False
                    continue
                if arm in result["phases"][phase]:
                    continue
                result["phases"][phase][arm]=score(section[arm],section["by_course_"+arm])
                tmp=args.output.with_suffix(".tmp")
                tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
                tmp.replace(args.output)
        if complete:
            break
        time.sleep(15)
