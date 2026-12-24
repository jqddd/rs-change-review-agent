"""Rebuild aggregate tables from the local, compact packet. Requires no model, login or network."""
from pathlib import Path
import json,hashlib,sys,argparse,math,collections
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recount,selection_effect,verify_followup,contribution,tempfile,shutil

def check(value,msg):
    if not value:raise ValueError(msg)
def same(a,b):
    if isinstance(b,dict):
        check(isinstance(a,dict) and set(a)==set(b),"keys mismatch")
        for k in b:same(a[k],b[k])
    elif isinstance(b,list):
        check(isinstance(a,list) and len(a)==len(b),"length mismatch")
        for v,w in zip(a,b):same(v,w)
    elif isinstance(b,float):
        check(math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),"numeric mismatch")
    else:check(a==b,"recount mismatch")
def doc(f):
    return json.loads((HERE/f).read_text(encoding="utf-8"))
def check_files():
    pairs=(HERE/"CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines()
    entries={}
    for row in pairs:
        hh,name=row.split("  ",1)
        check(name not in entries and Path(name).name==name and not (HERE/name).is_symlink(),"invalid packet manifest")
        h=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        check(h==hh,"changed file "+name)
        entries[name]=hh
    check({p.name for p in HERE.iterdir() if p.is_file() and p.name not in ("CHECKSUMS.sha256",".DS_Store")}==set(entries),"file set changed")
    return len(entries)
def request_check():
    r=recount.read(HERE/"requests.csv")
    check(len(r)==len({v["id"] for v in r})==1087,"request identities")
    check(collections.Counter(v["panel"] for v in r)==dict(rgb=593,sensor=494),"request counts")
    summary=doc("request-rates.json")
    for panel,group in (("combined",r),("rgb",[z for z in r if z["panel"]=="rgb"]),("sensor",[z for z in r if z["panel"]=="sensor"])):
        meta=summary[panel]
        check(len(group)==meta["requests"],"request count")
        for flag in ("correct_delivery","automatic","correct_task","has_product"):
            for system in ("agent","rules"):
                q=collections.defaultdict(list);t=collections.defaultdict(list)
                pairs=collections.Counter()
                total=0
                for row in group:
                    ok=row[system+"_"+flag]=="True";total+=int(ok)
                    q[row["task"],row["question"]].append(ok);t[row["task"]].append(ok)
                    pairs[(row["agent_"+flag]=="True",row["rules_"+flag]=="True")]+=1
                def avg(g):return sum(sum(w)/len(w) for w in g.values())/len(g)
                check(len(q)==meta["questions"] and len(t)==meta["goals"],"question inventory")
                same(dict(n=total,by_request=total/len(group),by_task=avg(t),by_question=avg(q)),meta[flag][system])
                for name,c in (("only_agent",(True,False)),("only_rules",(False,True)),("both",(True,True)),("neither",(False,False))):
                    check(pairs[c]==meta[flag][name],"wrong concordance")
    return len(r)
def auxiliary():
    def from_cols(rows,cols):
        return tuple(sum(int(v[q]) for v in rows) for q in cols)
    for panel in ("sensors","sensorcheck"):
        rows=recount.read(HERE/(panel+"-counts.csv"))
        result=recount.read(HERE/(panel+"-summary.csv"))
        check(len(rows)==494 and len(result)==4,"sensor size")
        for g in result:
            all_cases=[r for r in rows if r["domain"]==g["domain"]]
            shared=[r for r in all_cases if r["scored"]=="True"]
            check(len(all_cases)==int(g["n"]) and len(shared)==int(g["scored"]),"sensor support")
            check(sum(int(r["scored_pixels"]) for r in shared)==int(g["scored_pixels"]),"valid pixels")
            sums=from_cols(shared,("tp","fp","fn","tn"))
            check(sums==tuple(int(g[n]) for n in ("tp","fp","fn","tn")),"invalid matrix")
            same(recount.ratio_f1(sums),float(g["f1"]) if g["f1"] else None)
    rows=recount.read(HERE/"generic-counts.csv")
    groups=recount.read(HERE/"generic-summary.csv")
    check(len(rows)==593 and len(groups)==6,"generic support")
    for item in groups:
        shared=[r for r in rows if r["domain"]==item["domain"] and r["common"]=="True"]
        check(len(shared)==int(item["common"]),"generic common support")
        for tag in ("generic","specific"):
            sums=from_cols(shared,[tag+"_"+x for x in ("tp","fp","fn","tn")])
            same(recount.ratio_f1(sums),float(item[tag]) if item[tag] else None)
    cases=recount.read(HERE/"cases.csv")
    check(len(cases)==43 and len({r["key"] for r in cases})==43,"43-case audit")
    for key,aa,bb in (("primary",14,17),("transfer",12,9),("extension",1,1),("guard",0,0)):
        for name,n in (("agent",aa),("rules",bb)):
            matched=sum(v[name+"_delivery"]=="True" for v in cases if v["group"]==key)
            check(matched==n,"task delivery count changed")

def followup(draws):
    verify_followup.check_both(HERE,draws)
    hist=contribution.past(HERE,HERE/"history.json")
    lock=doc("analysis-lock.json")
    fresh=doc("new-sources.json")
    check(fresh["n"]==lock["n"]==966 and fresh["expected_controls"]==3544,"sample scope")
    check(fresh["order_sha256"]==lock["order"] and sum(fresh["parents"].values())==723,"parent inventory")
    source=doc("fresh-source-audit.json")
    check(source["cases"]==fresh["sources"] and source["parents"]==fresh["parents"] and source["frames"]==3118,"source coverage mismatch")
    check(source["counts"]==contribution.filehash(HERE/"fresh-counts.csv"),"source evidence mismatch")
    vals=collections.Counter();neg=collections.Counter()
    for rec in recount.read(HERE/"fresh-counts.csv"):
        if rec["method"]!="fixed_01":continue
        pos=int(rec["tp"])+int(rec["fn"])
        vals[rec["domain"]]+=pos;neg[rec["domain"]]+=int(not pos)
    same(dict(vals),source["positive"]);same(dict(neg),source["empty"])
    check(lock["prior_frames"]+lock["frames"]==3118 and not lock["duplicate_frames"],"frame inventory")
    for loc,name in [("new-sources.json","confirmation/sources.json"),("history.json","confirmation/history.json"),
                     ("FOLLOWUP.md","protocol/FOLLOWUP.md"),("confirm_math.py","confirm_math.py")]:
        check(contribution.filehash(HERE/loc)==lock["files"][name],"frozen input mismatch")
    original={r["id"]:r for r in recount.read(HERE/"requests.csv")}
    with tempfile.TemporaryDirectory() as tmp:
        for tag in ("fresh","development"):
            folder=Path(tmp)/tag;folder.mkdir()
            for name in ["counts.csv","requests.csv","results.json","evidence.json"]+(["sensor.csv"] if tag=="development" else []):
                shutil.copyfile(HERE/(tag+"-"+name),folder/name)
            proof=contribution.readjson(folder/"evidence.json")
            check(proof["analysis"]==contribution.filehash(HERE/"analysis-lock.json"),"frozen study mismatch")
            same(proof["history"],doc("history.json")["f1"])
            calc=contribution.calculate(folder,tag)
            same(dict(history=hist,**calc),doc(tag+"-contribution.json"))
            for mode,r in proof["executions"].items():
                check(proof["web"][mode]["batch"]==r["batch"],"wrong job link")
                if mode.startswith("next"):check(lock["jobs"][mode]==r["pin"],"job drift")
            for rec in recount.read(folder/"requests.csv"):
                k=rec["id"]
                if tag=="fresh":check(k not in original,"duplicate ID")
                else:
                    x=original[k]
                    check(all(rec[f]==x[f] for f in ("question","task","source","domain")),"changed development row")
                    if rec["arm"]!="agent":
                        arm="agent" if rec["arm"]=="original" else "rules"
                        check(all(x[arm+"_"+f]==rec[f] for f in ("selected","receipt","status","eligible","correct_delivery","automatic")),"different baseline")
    print("已独立核算参考表、两轮任务交付、问法、候选替换和逐类传感器计数。")
def m3_summary(proof,grouped):
    rows=proof["batches"]
    check(not proof["pending"] and set(rows)==set(grouped)|{"custom"},"missing M3 audit")
    check(len({x["batch"] for x in rows.values()})==len(rows),"duplicate M3 batch")
    daily={"rs_inspect_pair_grid","rs_check_image_quality","rs_review_change_mask","rs_summarize_change_statistics"}
    check(sorted(daily)==proof["daily"],"daily workflow")
    totals=collections.Counter()
    for key,row in rows.items():
        if key!="custom":check(row["batch"]==grouped[key]["batch"],"mismatched M3 batch "+key)
        totals.update(requests=row["requests"],m3=row["m3"])
        check(row["m3"]==0 and set(row["scene"])<=daily,"unexpected registration")
        for arm in ("inference_and_selection","controls","scene"):
            calls=row[arm]
            check(all(t.startswith("rs_") and not any(s in t.lower() for s in ("alignment","registration","coregister","loretta","cargo"))
                      and type(n) is int and n>0 for t,n in calls.items()),"unexpected call")
            totals[arm]+=sum(calls.values())
            totals["calls"]+=sum(calls.values())
        detail=row["checked"]
        for flag,tool in (("unchecked_selection","rs_select_change_tools"),("unchecked_profile","rs_analyze_image_pair")):
            check(0<=detail.get(flag,0)<=row["inference_and_selection"].get(tool,0),"audit field "+flag)
        if key in ("custom","check","all"):
            check(detail["geometry_false"]==row["requests"],"geometry flag count")
        elif key!="tinyfixed":
            check(detail["bypass"]==row["requests"],"missing bypass field")
        check(sum(row["controls"].values())=={"control":2184,"nextcontrol":3544,"tinyfixed":1559}.get(key,0),"control count")
        totals.update(detail)
    same(dict(totals),proof["total"])
    return totals["calls"]
def main(draws):
    n=check_files()
    recomputed=recount.audit(HERE,draws)
    expected=doc("independent.json")
    if not draws:expected.pop("bootstrap")
    same(recomputed,expected)
    same(selection_effect.analyze(HERE),doc("ranking.json"))
    c=request_check()
    auxiliary()
    r=recomputed["checks"][0]
    print(f"已核验 {n} 个文件，{c} 条请求，主比较 {recomputed['n']} 对共同样本。")
    print(f"宏 F1   Agent {r['agent']:.4%}    最强尺寸固定 {r['value']:.4%}    差值 {r['gap']*100:+.4f} 个百分点。")
    if draws:
        b=recomputed["bootstrap"]["versus_reselected"]
        print(f"重新选优的配对区间 [{b['low']*100:+.4f}, {b['high']*100:+.4f}] 个百分点。")
    print("首轮请求交付、各传感器有效像素与同一问题对照均已复算。")
    followup(draws)
    import verify_paired
    verify_paired.read_all(HERE,draws)
    import extra_recount
    emitted=doc("receipts.json")
    grouped=emitted["workbench"]
    check(len(grouped)==len(set(v["task"] for v in grouped.values()))==21,"missing native reports")
    calls=m3_summary(doc("no-m3.json"),grouped)
    print(f"已核对 22 批记录的工具计数，共 {calls:,} 次调用，独立配准为 0 次。")
    for name in ("fresh","development","dsfresh","dsbase","dsmix","joined","factors"):
        for mode,entry in doc(name+"-evidence.json")["web"].items():
            check(all(entry[k]==value for k,value in grouped[mode].items()),"different workbench task "+mode)
    for file,mode in (("dsprobe-results.json","dsprobe"),("single-evidence.json","tinyfixed")):
        entry=doc(file)["web"]
        check(all(entry[k]==value for k,value in grouped[mode].items()),"additional proof mismatch")
    extra_recount.run(HERE,draws)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--bootstrap",action="store_true")
    main(5000 if p.parse_args().bootstrap else 0)
