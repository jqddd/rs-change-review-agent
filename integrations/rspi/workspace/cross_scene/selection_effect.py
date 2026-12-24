"""Separate the task / eligibility decision from the ranking of compatible models.

The only inputs are committed decisions and common-support integer confusion counts.
No images, checkpoints, workbench calls, outcome-based per-image choices or label files.
"""
from collections import Counter
import json,math
from pathlib import Path
import recount

BIFA="rs_bifa_sysu_detect_changes"
CF="rs_changeformer_detect_mixed_changes"
SMALL={BIFA:"fixed_01",CF:"fixed_04","rs_mci_detect_roads":"fixed_07",
       "rs_forestchat_detect_forest_changes":"fixed_10"}
LARGE={"rs_bifa_dsifn_detect_changes":"fixed_01","rs_bifa_clcd_detect_changes":"fixed_02",
       "rs_mambascd_detect_semantic_changes":"fixed_03"}
DUO={BIFA,CF}
check=recount.require

def compare(decisions,series):
    chosen=Counter()
    sets=Counter()
    features=Counter()
    eligible=set()
    seen=set()
    for r in decisions:
        key=r["id"]
        check(key not in seen,"duplicate decision")
        seen.add(key)
        may=r["candidates"].split(" | ") if r["candidates"] else []
        check(len(may)==len(set(may))==int(r["eligible"]),"bad eligibility count")
        options=set(may)
        tool=r["selected"]
        check(not tool or tool in options,"ineligible decision")
        if len(options)>1:
            sets[" | ".join(sorted(options))]+=1
            if options==DUO:chosen[tool or "none"]+=1
        if key not in series:continue
        record=series[key]
        check(record["domain"]==r["domain"],"source mismatch")
        m=SMALL if r["domain"] in recount.SMALL else LARGE
        check(tool in m and r["binary_available"]=="True","unsupported tool on primary support")
        check(record["methods"]["agent"]==record["methods"][m[tool]],"selected model differs from its independent prediction")
        if options==DUO:
            eligible.add(key)
            features[tool]+=1
    check(set(series)<=seen,"missing decision")
    base=recount.charts(series)
    actual=base["agent"]["macro"]
    static=max(base[k]["macro"] for k in recount.FIXED)
    def replace(tool):
        new={}
        for k,v in series.items():
            entry=v["methods"]
            src=SMALL[tool] if k in eligible else "agent"
            new[k]=dict(domain=v["domain"],methods={"variant":entry[src]})
        return recount.charts(new,("variant",))["variant"]["macro"]
    b=replace(BIFA)
    c=replace(CF)
    stronger=max(b,c)
    ag=actual-static
    first=stronger-static
    second=actual-stronger
    check(math.isclose(ag,first+second,abs_tol=1e-12),"gap calculation")
    return dict(requests=len(seen),shared=len(series),multi=sum(sets.values()),option_sets=dict(sets),
                two_options=sum(chosen.values()),chosen=dict(chosen),common_choices=dict(features),
                swapped_set=len(eligible),agent=actual,static=static,always_bifa=b,always_cf=c,
                first_stage_gap=first,ranking_gap=second,total_gap=ag)
def analyze(folder):
    return compare(recount.read(folder/"decisions.csv"),recount.readcounts(folder/"counts.csv"))
if __name__=="__main__":
    print(json.dumps(analyze(Path(__file__).resolve().parent),ensure_ascii=False,indent=2))
