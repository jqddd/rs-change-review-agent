"""Write the project’s self-contained Chinese evidence viewer from the published results."""
from briefing import *
from report import STATE,GROUP
from compare_requests import yes
PAGE=D/"变化监测实测.html"
def trim(m):
    short={"rs_fc_siam_diff_detect_urban_changes":"FC-Siam-Diff","rs_prithvi_segment_burn_scars":"Prithvi BurnScars",
        "rs_bbunet_detect_new_landslides":"BBUNet","rs_floodvit_detect_sar_floods":"FloodViT",**NAMES}
    return short.get(m,m or "未调用检测器")
def package(z):
    h=z["main"];order=list(METHODS);nominal=h["primary"]
    path=D/"metrics/monitoring"/h["agent"]["batch"]
    names={"agent":"本机 Agent",**{k:v["description"] for k,v in h["summary"].items() if k!="agent"}}
    groups={k:dict(title=names[k],score=v["macro_f1"],tasks=z["recount"]["scores"][k]["tasks"],
       micro=v["micro_f1"],iou=v["macro_iou"],fp=v["fp"],fn=v["fn"])
       for k,v in h["summary"].items()}
    evidence=recount.read(D/"metrics/combined/requests.csv")
    ids={};items=[]
    for r in evidence:
        theory=bool(yes(r["agent_correct_delivery"]))
        status="完成" if yes(r["agent_automatic"]) else "待复核" if theory else "需求未匹配" if yes(r["agent_has_product"]) else "无产物"
        k=r["id"]
        ids[k]=len(items)
        items.append(dict(id=k,p=r["panel"],t=r["task"],g=r["agent_detected"],d=r["source"],
             q=r["question"],s=status,state=STATE.get(r["agent_status"],r["agent_status"]),m=trim(r["agent_selected"]),
             n=int(r["agent_eligible"]),r=trim(r["rules_selected"]),ok=yes(r["rules_correct_delivery"]),
             h=r["agent_receipt"][:16],rh=r["rules_receipt"][:16]))
    pairs=recount.readcounts(path/"counts.csv")
    for k,v in pairs.items():
        vals=[recount.ratio_f1(v["methods"][m]) for m in order]
        items[ids[k]]["scores"]=[round(f,6) if f is not None else None for f in vals]
        items[ids[k]]["parent"]=v["parent"]
    check(len(items)==1087 and len(ids)==1087 and sum("scores" in x for x in items)==h["n"],"dashboard data incomplete")
    c=h["bootstrap"]["versus_reselected"];ci=h["bootstrap"]["versus_each"]
    cov=z["pool"]["combined"];sensor=z["sensors"]["details"]["groups"]
    tasks={t:TASKS[t] for t in sorted(z["pool"]["by_task"])}
    g=z["generic"]["details"]["common"]
    return dict(baseline=nominal,manual=h["manual"],order=order,tasks=tasks,arm=groups,items=items,
            goals=list(recount.TARGETS),n=h["n"],missing=len(h["missing"]),lower=h["worst_case"]["gap"],
            caption=diagnose_verdict(h),primary_ci=c,ci=ci,
            by_goal=[dict(id=k,name=tasks[k],n=row["requests"],a=row["correct_delivery"]["agent"]["n"],b=row["correct_delivery"]["rules"]["n"]) for k,row in z["pool"]["by_task"].items()],
            rates=cov["correct_delivery"],q=cov["questions"],facts=h["coverage"],sensor=sensor,
            generic=g,small=describe_tasks(z),runs={k:y["task"] for k,y in z["web"].items()})
def write():
    z=load(FOLDER/"audit.json")
    payload=package(z)
    template=(D/"viewer.template.html").read_text(encoding="utf8")
    check(template.count("{{OBSERVATIONS}}")==1,"invalid report template")
    text=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c").replace("&","\\u0026")
    html=template.replace("{{OBSERVATIONS}}",text)
    check(not any(v in html for v in ("<iframe","src=\"http","fetch(","/Users/","http://","https://","wxid_")),"unexpected link or private path")
    PAGE.write_text(html,encoding="utf8")
    print(PAGE.name,PAGE.stat().st_size,sha(PAGE))
if __name__=="__main__":write()
