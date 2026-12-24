"""Read only the public experiment records used by the current RSPi reports. No inference."""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from final_integrity import check_frozen, read, require, sha, JOBS

SCENE={"rs_inspect_pair_grid","rs_check_image_quality","rs_review_change_mask","rs_summarize_change_statistics"}
M3=("alignment","registration","loretta","cargo","coregister","coregistration")
LABELS={
    "check":"十八类功能检查 · 规则","all":"十八类功能检查 · 本机","custom":"自定义请求",
    "mixed":"首轮光学 · 本机","control":"首轮光学 · 规则及固定","generic":"首轮光学 · 通用问题",
    "sensors":"补充四类 · 本机","sensorcheck":"补充四类 · 规则",
    "nextprobe":"九类预检 · 规则","nextagent":"五类新图 · 本机改进","nextbase":"五类新图 · 本机原版",
    "nextmix":"九类混排 · 本机改进","nextcontrol":"五类新图 · 规则及固定",
    "joinedbase":"九类混排 · 本机原版","joinedrule":"九类混排 · 规则",
    "guideonly":"五类新图 · 只加说明","memoryonly":"五类新图 · 只加经验",
    "dsprobe":"九类试跑 · DeepSeek","dsfresh":"五类新图 · DeepSeek 改进","dsmix":"九类混排 · DeepSeek 改进",
    "dsbase":"五类新图 · DeepSeek 原版","tinyfixed":"前后两轮 · 固定 TinyCD"}
DIRECT={"check","all","custom"}
BATCHES={v:k for k,v in JOBS.items()}|{"tinyfixed":"tinyfixed"}
def checked(path,digest):
    sha(path,digest)
    return read(path)
def safe(key):
    require(re.fullmatch(r"[a-zA-Z0-9_-]+",key) is not None,"invalid local reference")
    return key
def seen(call,allowed,tally,counts):
    t=call["tool"]
    require(t in allowed and not any(k in t.lower() for k in M3),"unapproved tool "+t)
    tally[t]+=1
    if t in ("rs_select_change_tools","rs_analyze_image_pair") and call["ok"]:
        info=call["result"]["diagnostics"]
        if t=="rs_select_change_tools":
            require(info["alignment_check_performed"] is False and info["geometry_verified"] is False,"selector evaluated geometry")
            counts["unchecked_selection"]+=1
        else:
            require(info["alignment"]["method"]=="not_evaluated" and info["alignment"]["status"]=="unknown","profile evaluated geometry")
            counts["unchecked_profile"]+=1
def inspect(mode,group,allow,seals):
    if mode=="custom":
        pub=read("runs/f81651639868290f/report/published.json")
        b=pub["batch"]
        require(b=="f81651639868290f","custom batch")
    else:
        web=read("logs/web-"+mode+".json")
        b=safe(web["batch"])
        pub=read(f"{group}/{b}/report/published.json")
        require(web["mode"]==mode and web["task"]==pub["task"],"web report")
    require(pub["batch"]==b and re.fullmatch(r"[a-f0-9]{16}",b) is not None,"wrong batch")
    file=D.parent/"workbench"/"project"/"outputs"/safe(pub["task"])/"report.md"
    require(str(file)==pub["report"],"incorrect report path")
    sha(file,pub["reportHash"])
    base=D/group/b
    tr=read(base/"transport.json")
    require(tr["batch"]==b and tr["server"]=="rs_cross_scene_workbench","wrong workbench")
    main=Counter();fixed=Counter();review=Counter();counts=Counter()
    if mode in DIRECT:
        rows=tr["receipts"]
        require(len({r["key"] for r in rows})==len(rows)==(1 if mode=="custom" else 43),"request list")
        for r in rows:
            k=safe(r["key"])
            p=base/k
            x=checked(p/"result.json",r["checksum"])
            require(r["batch"]==x["batch"]==b and x["key"]==k and x["geometry_verified"] is False,"geometry flag")
            counts["geometry_false"]+=1
            calls=read(p/"invocations.json") if (p/"invocations.json").is_file() else []
            require([v["tool"] for v in calls]==[v["tool"] for v in x["calls"]],"function calls")
            for v in calls:seen(v,allow,main,counts)
            if x["scene"]:
                require(x["scene"]["geometry_verified"] is False,"review flag")
                for v in x["scene"]["stages"]:seen(v,SCENE,review,counts)
        digest=sha(base/"transport.json")
    else:
        name=BATCHES[mode]
        rec=tr["receipt"]
        digest=rec["sha256"]
        x=checked(base/"closed.json",digest)
        require(tr["tool"]=="run_monitoring_panel" and rec["batch"]==x["batch"]==b,"transport")
        require(tr["experiment"]==rec["name"]==x["name"]==name and x["seal"]==rec["seal"]==seals[name],"seal")
        cfg=checked("protocol/"+name+".job.json",x["seal"])
        rows=x["receipts"]
        require(len(rows)==rec["count"]==cfg["count"],"size")
        if mode=="tinyfixed":
            require(set(rows)==set(cfg["order"]["mixedlocal"]+cfg["order"]["nextagent"]),"fixed coverage")
            for k,h in rows.items():
                row=checked(base/"records"/(safe(k)+".json"),h)
                calls=checked(base/"fixed"/k/"invocations.json",row["manifest"])
                require(row["id"]==k and len(calls)==1 and row["tool"]==calls[0]["tool"] and calls[0]["ok"],"TinyCD receipt")
                seen(calls[0],allow&{"rs_tinycd_detect_buildings","rs_tinycd_detect_tiles"},fixed,counts)
        else:
            live=checked(base/"live.json",x["live_sha256"])
            require(live["order"]==cfg["order"] and set(live["receipts"])==set(rows)==set(live["order"]),"incomplete panel")
            for k in live["order"]:
                row=checked(base/"records"/(safe(k)+".json"),rows[k])
                dec=checked(base/"decisions"/(k+".json"),live["receipts"][k])
                require(row["id"]==k and row["live"]==dec,"decision linkage")
                p=base/"live"/k
                calls=checked(p/"invocations.json",dec["files"]["invocations.json"])
                trace=checked(p/"adaptive_result.json",dec["files"]["adaptive_result.json"])
                require(trace["stages"]==dec["calls"] and [v["tool"] for v in calls]==[v["tool"] for v in dec["calls"]],"decision calls")
                if trace["alignment_confirmed"] is True:counts["bypass"]+=1
                for v in calls:seen(v,allow,main,counts)
                for tool,val in row["controls"].items():
                    path=base/"fixed"/safe(tool)/k/"invocations.json"
                    ctr=checked(path,val["receipt"])
                    require(len(ctr)==1 and ctr[0]["tool"]==tool==val["tool"] and ctr[0]["ok"]==val["ok"],"control linkage")
                    seen(ctr[0],allow,fixed,counts)
            require(sum(fixed.values())==sum(x["controls"].values())==cfg.get("controls_expected",sum(fixed.values())),"control coverage")
    return dict(batch=b,requests=len(rows),inference_and_selection=dict(main),controls=dict(fixed),scene=dict(review),
                checked=dict(counts),receipt=digest,m3=0)
def compute(available=False):
    pins=check_frozen()
    audit=read("discovery/audit.json")
    allow=set(checked("discovery/tools.json",audit["tools"]))-set(audit["blocked"])
    require(not any(any(k in t.lower() for k in M3) for t in allow),"alignment tool exposed")
    daily=read("../workbench/deployment.json")["services"]["scene_review"]["tools"]
    require(len(daily)==4 and set(daily)==SCENE,"unexpected daily tool")
    require(set(LABELS)==set(BATCHES)|DIRECT,"coverage list")
    data={};total=Counter()
    for name in LABELS:
        if available and name not in DIRECT and not (D/"logs"/("web-"+name+".json")).exists():continue
        item=inspect(name,"runs" if name in DIRECT else "panels",allow,pins["jobs"])
        data[name]=item
        total.update(requests=item["requests"],m3=item["m3"],**{k:sum(item[k].values()) for k in ("inference_and_selection","controls","scene")})
        total.update(item["checked"])
    require(len({r["batch"] for r in data.values()})==len(data),"repeated batch")
    total["calls"]=sum(total[k] for k in ("inference_and_selection","controls","scene"))
    return dict(batches=data,total=dict(total),daily=sorted(daily),pending=[k for k in LABELS if k not in data])
def explain(x):
    t=x["total"];b=x["batches"]
    lines=["# M3 在工作台实测中的核验","",
        f'**已核对 {len(b)} 批工作台记录，共 {t["calls"]:,} 次工具调用。独立配准或配准质量检查为 0 次。** 日常 Scene C 的四项接口也不包含 M3。原算法和旧实验保留。',
        "","使用范围是当前 RSPi 实验及其固定流程对照。按批次重复运行的同一张图会分别计入。一次工具调用可能处理多个窗口，调用次数不等于独立样本数。前 100 条属于五类新图批次，不重复相加。","",
        "| 已登记批次 | 请求 | 选择、分析与推理 | 固定推理 | Scene C 检查与复核 | M3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for k,row in b.items():
        cols=[row["requests"]]+[sum(row[f].values()) for f in ("inference_and_selection","controls","scene")]+[row["m3"]]
        lines.append("| "+LABELS[k]+" | "+" | ".join(f"{a:,}" for a in cols)+" |")
    if x["pending"]:lines.extend(["","尚未计入的批次有"+"、".join(LABELS[z] for z in x["pending"])+"。"])
    lines.extend(["","## 怎样理解日志","",
        f'- 成功的候选选择中，{t["unchecked_selection"]:,} 次同时写有 `alignment_check_performed=false` 和 `geometry_verified=false`。{t["unchecked_profile"]:,} 次影像分析明确写有 `not_evaluated`。没有把未调用选择器的请求算作成功选择。',
        f'- 混排请求中有 {t.get("bypass",0):,} 条记录 `alignment_confirmed=true`。工作台用这个参数沿用公共数据原网格，跳过旧的独立配准门槛。它不能证明几何精度。功能测试和自定义请求另核对了 {t["geometry_false"]} 份 `geometry_verified=false` 的结果。',
        "- 日常工作台保留原网格检查、图像质量检查、掩膜复核和变化统计。数据来源登记和点云算法 M3C2 都与独立配准门槛分开。",
        "- 各组均跳过 M3。现有分数只能比较这一条件下的调度与模型，无法据此判断删除 M3 的净收益，也无法保证错位影像的误报风险不增加。","","## 如何复核","",
        "在本机实验目录运行 `python3 -I -S -B audit_no_m3.py"+(" --available" if x["pending"] else "")+"`。程序从工作台报告核对到封存配置、逐条决策和实际调用文件。功能检查另外核对结果摘要、工具顺序和 Scene C 记录。只读现有批次，无需 API 或重新推理。可查看[按工具计数与批次摘要](metrics/no-m3.json)。",""])
    return "\n".join(lines)
def main():
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--available",action="store_true")
    args=cmd.parse_args()
    data=compute(args.available)
    dest=D/"metrics"/"no-m3.json"
    dest.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    (D/"M3移除核验.md").write_text(explain(data),encoding="utf-8")
    print(len(data["batches"]),"batches",data["total"])
if __name__=="__main__":main()
