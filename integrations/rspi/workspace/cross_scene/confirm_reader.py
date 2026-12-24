"""Common display tables for the read-only, post-closure workbench and local reports."""
from pathlib import Path
import hashlib,json,math
import confirm_math as cm
from contribution import readjson,require,filehash
from collections import Counter,defaultdict

D=Path(__file__).resolve().parent
C=D/"confirmation"
ROLES={"agent":"参考调度","original":"原调度","rules":"关键词"}
PHASES={"fresh":"新样本复验","development":"九类回测"}
TASKS=dict(T02="道路",T03="综合地物",T04="地类语义",T05="森林",T06="耕地",
           T08="雷达洪水",T09="火烧迹地",T10="滑坡",T14="多光谱城市变化")
SOURCES={"road":"LEVIR-MCI 道路","land256":"SYSU-CD","land512":"DSIFN-CD","semantic":"SECOND",
         "forest":"JL1-CD-Trees","forest480":"Forest-Change","crop":"CLCD",
         "urban":"OSCD","burn":"HLS BurnScars","slide":"GBMT-SLID","flood":"Kuro Siwo"}
SHORT={"rs_bifa_sysu_detect_changes":"BiFA-SYSU","rs_changeformer_detect_mixed_changes":"ChangeFormer-DSIFN",
       "rs_bifa_dsifn_detect_changes":"BiFA-DSIFN","rs_mci_detect_roads":"MCI-Road",
       "rs_forestchat_detect_forest_changes":"ForestChat","rs_bifa_clcd_detect_changes":"BiFA-CLCD",
       "rs_mambascd_detect_semantic_changes":"MambaSCD-SECOND",
       "rs_fc_siam_diff_detect_urban_changes":"FC-Siam-Diff","rs_prithvi_segment_burn_scars":"Prithvi BurnScars",
       "rs_bbunet_detect_new_landslides":"BBUNet","rs_floodvit_detect_sar_floods":"FloodViT"}
METRICS=dict(macro="五类等权",micro="合并所有像素",source="数据源等权",size256="只计 256",size512="只计 512",
             **{"omit_"+v:"去掉"+v for v in cm.PRIORITY})
def source(d,phase):
    return "RB-SCD" if d=="road" and phase=="development" else SOURCES[d]
def label(k):
    if k in ROLES:return ROLES[k]
    if k in cm.BASE:
        i=cm.BASE.index(k)
        return ("BiFA-SYSU","ChangeFormer-DSIFN","MCI-Road","ForestChat")[i//3]+" / "+("BiFA-DSIFN","BiFA-CLCD","MambaSCD-SECOND")[i%3]
    return {"table_bifa":"已知任务表 · BiFA","table_cf":"已知任务表 · ChangeFormer",
            "strict_vote":"全模型严格多数","tie_vote":"全模型平票算变化",
            "contract_bifa":"同候选固定 BiFA","contract_cf":"同候选固定 ChangeFormer"}[k]
def pc(v):return f"{v:.2%}" if v is not None else "无定义"
def diff(v):
    if v is None:return "无定义"
    return f"{100*v:+.2f}" if abs(v)>.00005 else "0.00"
def gap(v):return diff(v)+" 个百分点" if v is not None else "无定义"
def interval(x):
    if not x or not x["included"]:return "无定义"
    return f'[{diff(x["low"])}, {diff(x["high"])}]'
def majority(z):
    if not z.get("included"):return "有效重抽不足，无法判断方向"
    if z["low"]>0:return "在本批样本上有稳定提升"
    if z["high"]<0:return "在本批样本上稳定落后"
    return "区间包含零，未证明稳定提升"
def pct_count(r):
    return f'{r["n"]}/{r["requests"]}（{pc(r["raw"])}）'
def summary(x):
    p=x["primary"];first=p["checks"][0]
    ci=p["bootstrap"]["best"]
    return f'参考调度与尺寸固定流程共同评分 {p["n"]}/{x["n"]} 对，五类宏 F1 分别为 {pc(first["agent"])} 和 {pc(first["fixed"])}。差值 {gap(first["gap"])}，95% 区间 {interval(ci)} 个百分点。'
def compact(x):
    return {k:{name:d[name] for name in ("macro","macro_iou","micro","pooled","by_goal")} for k,d in x["summary"].items() if k not in cm.OTHER}
def paths_for(phase,x):
    """Every comparison stays on its actual support. Never borrow the main cohort's F1."""
    primary=x["primary"];h=primary["checks"][0]
    boot=primary["bootstrap"]
    arr=[]
    def compare(title,group,baseline,kind,ci=None,details=""):
        block=x[group]
        item=dict(name=title,method=baseline,support=group,samples=block["n"],kind=kind,interval=ci,notes=details)
        if "undefined" in block:
            item.update(missing=block["undefined"]);arr.append(item);return
        scores=block["summary"]
        left=scores["agent"];right=scores[baseline]
        item.update(agent=left["macro"],fixed=right["macro"],gap=left["macro"]-right["macro"],reference=label(baseline),
                    breakdown=[dict(goal=t,a=left["by_goal"][t],b=right["by_goal"][t],
                                    n=sum(v["n"] for k,v in left["by_source"].items() if cm.SPLITS[k]==t)) for t in cm.PRIORITY],
                    micro=[left["micro"],right["micro"]],pooled=[left["pooled"],right["pooled"]])
        arr.append(item)
    compare("最强尺寸固定组合","primary",h["best"],"主比较",boot["best"],"按输入尺寸各固定一个模型，12 个组合中事后选优。每次重抽也重新选优。")
    for k,name in (("original","matched"),("rules","keywords")):
        block=x[name]
        compare(ROLES[k],name,k,"相同输入",block.get("bootstrap",{}).get("paired",{}).get(k),
                "只看双方都有同网格输出的图。错误目标有掩膜也保留。下方按目标交付率涵盖所有请求。")
    compare("给定正确任务的最强固定表","primary",h["manual"],"已知任务",boot["table"],"预先告知正确任务类型，仅在综合地物的 256 像素输入上有两种选法。两表中取较强者。")
    compare("最强全模型投票","primary",h["vote"],"全部模型",boot["vote"],"各尺寸所有候选先各推理一次。比较严格多数、平票算变化两种规则，取较强者。")
    compare("缺失像素全错的下界","lower",x["lower"]["checks"][0]["best"],"缺失影响",None,"将所有未交付掩膜的像素计错。这里只给出极端下界，不能当作模型实际输出。")
    if phase=="fresh":
        for k in sorted(cm.FIXED,key=lambda t:-primary["summary"][t]["macro"]):
            compare(label(k),"primary",k,"指定方案",boot["paired"][k],"本项在重抽中固定使用指定对照。主结论使用每轮重新选优的区间。")
    return arr
def packaged(phase):
    require(phase in PHASES,"bad phase")
    root=C/phase
    results=readjson(root/"results.json");receipt=readjson(root/"evidence.json")
    require(receipt["analysis"]==filehash(C/"analysis-lock.json"),"wrong analysis version")
    require(filehash(root/"requests.csv")==receipt["requests"] and filehash(root/"counts.csv")==receipt["counts"],"different inputs")
    for item in receipt["web"].values():item.pop("session",None)
    return dict(result=results,evidence=receipt,explain=readjson(root/"contribution.json"))
def questions(phase):
    pool=defaultdict(lambda:defaultdict(list))
    for r in cm.read(C/phase,"requests.csv"):
        pool[r["task"],r["question"]][r["arm"]].append(r)
    out=[]
    for (task,q),items in sorted(pool.items()):
        row=dict(q=q,task=task,n=len(items["agent"]))
        for code,rows in items.items():
            require(len(rows)==row["n"],"unmatched wording")
            tool=Counter(SHORT.get(r["selected"],r["selected"] or "无产物") for r in rows)
            row[code]=dict(hit=sum(r["correct_delivery"]=="True" for r in rows),
             auto=sum(r["automatic"]=="True" for r in rows),tools=dict(tool),detected=dict(Counter(r["detected"] for r in rows)))
        out.append(row)
    require(sum(v["n"] for v in out)==(966 if phase=="fresh" else 1087),"question inventory")
    return out
def panel(phase,doc,phrases):
    x=doc["result"];e=doc["evidence"];details=doc["explain"]
    main=x["primary"];ck=main["checks"][0];ci=main["bootstrap"]["best"]
    return dict(name=PHASES[phase],n=x["n"],total=x["contacts"],switches=e["shuffle_switches"],questions=phrases,
        units=sum(main["bootstrap"]["units"].values()),statement=majority(ci),comparison=paths_for(phase,x),
        selection={k:{f:v[f] for f in ("none","single","multi","detector_calls")} for k,v in x["delivery"].items()},
        coverage={k:dict(overall=v["overall"],tasks=v["tasks"])for k,v in x["delivery"].items()},
        wins=details["paired"],components=details["components"],profiles=details["profiles"],sensors=details["sensors"],
        checks=[dict(**r,label=METRICS[r["metric"]],model=label(r["best"])) for r in main["checks"]],
        by_source=[dict(k=d,name=source(d,phase),goal=cm.SPLITS[d],a=main["summary"]["agent"]["by_source"][d],
                   b=main["summary"][ck["best"]]["by_source"][d],units=main["bootstrap"]["units"][d]) for d in cm.SPLITS if d in main["counts"]],
        ids={k:v["task"] for k,v in e["web"].items()})
def write_page(data,dest):
    template=(D/"independent.template.html").read_text(encoding="utf8")
    text=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c").replace("&",r"\u0026")
    html=template.replace("{{VERIFIED}}",text)
    require(template.count("{{VERIFIED}}")==1 and not any(t in html for t in
        ("{{VERIFIED}}","http://","https://","/Users/","/private/","<iframe","fetch(","WebSocket(","<script src=")),"unsafe or incomplete page")
    dest.write_text(html,encoding="utf8")
def show():
    parts={phase:panel(phase,packaged(phase),questions(phase)) for phase in PHASES}
    payload=dict(tasks=TASKS,methods=ROLES,panels=parts)
    dest=D/"独立复验.html"
    write_page(payload,dest)
    print(dest.name,dest.stat().st_size,filehash(dest))
if __name__=="__main__":show()
