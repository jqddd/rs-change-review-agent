"""Local evidence viewer for all 12 fixed combinations. Completely independent of the model services."""
import json,hashlib,sys
from pathlib import Path
import confirm_math as cm
from confirm_reader import source
D=Path(__file__).resolve().parent
C=D/"confirmation"
B=D/"deepseek"
P=D/"specialist"
def read(p):return json.loads(p.read_bytes())
def key(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def short(summary,domains):
    return dict(f=summary["macro"],pooled=summary["micro"],targets=[summary["by_goal"][k] for k in cm.PRIORITY],
                domains=[summary["by_source"][d]["f1"] for d in domains])
def collect(folder,method,title,phase="fresh",tiny=None):
    verified=read(folder/"evidence.json")
    for f in ("counts","requests"):cm.need(verified[f]==key(folder/(f+".csv")),"changed input")
    data=cm.parse(folder);dom=cm.domain_order(data)
    result=read(folder/"results.json")
    group=cm.view(data,("rules",*cm.FIXED)) if method=="rules" else result["primary" if method=="agent" else "original"]
    target=group["checks"][0]
    n=group["n"]
    scores=group["summary"]
    real=[v for v in data.values() if method in v["masks"]]
    cm.need(n==len(real),"support mismatch")
    def get(m):
        cur=short(scores[m],dom)
        cm.need(cur==short(cm.describe(real,dom,m),dom),"inconsistent matrix")
        return cur
    cfg=dict(title=title,n=n,total=len(data),source=[source(d,phase)for d in dom],domain=[cm.SPLITS[d]for d in dom],
       sides=[256 if d in cm.SMALL else 512 for d in dom],supports=[group["counts"][d]for d in dom],
       agent=get(method),fixed=[get(m) for m in cm.BASE],best=cm.BASE.index(target["best"]),
       known=get(target["manual"]),known_tool="BiFA-SYSU" if target["manual"]=="table_bifa" else "ChangeFormer-DSIFN",
       vote=get(target["vote"]),vote_rule=target["vote"],
       lower=cm.view(data,(method,*cm.FIXED),bound=True)["checks"][0]["agent"],
       correct=result["rgb"][method]["overall"]["correct_delivery"]["n"],auto=result["rgb"][method]["overall"]["automatic"]["n"],
       switched=verified["shuffle_switches"],phase=phase)
    if tiny is not None:
        subset=tiny["fresh" if phase=="fresh" else "first"]
        for k,s in data.items():
            r=subset[k]
            cm.need(s["pos"]==r["pos"] and s["domain"]==r["domain"] and s["parent"]==r["parent"],"supplement mismatch")
            s["masks"]["tiny"]=r["masks"]["tiny"]
        cfg["tiny"]=short(cm.describe(real,dom,"tiny"),dom)
    cm.need(cfg["fixed"][cfg["best"]]["f"]==max(a["f"] for a in cfg["fixed"]),"bad automatic choice")
    return cfg
def build(final=False):
    tiny=None
    if (P/"evidence.json").exists():
        import fixed_math
        cm.need(key(P/"counts.csv")==read(P/"evidence.json")["counts"],"fixed arm changed")
        tiny=fixed_math.parse(P/"counts.csv")
    options=[(B/"dsfresh","agent","DeepSeek 加说明与历史","fresh"),(B/"dsbase","agent","DeepSeek 原调度","fresh"),
         (C/"fresh","agent","Qwen 加说明与历史","fresh"),(C/"fresh","original","Qwen 原调度","fresh"),
         (C/"fresh","rules","关键词规则型 Agent","fresh"),(B/"dsmix","agent","DeepSeek 九类回测中的 RGB","development"),(C/"development","agent","Qwen 九类回测中的 RGB","development"),
         (C/"development","original","Qwen 首轮原调度","development"),(C/"development","rules","关键词规则型 Agent 首轮","development")]
    inputs=[]
    for folder,method,title,phase in options:
        if (folder/"results.json").exists():inputs.append(collect(folder,method,title,phase,tiny))
    cm.need(len(inputs)>=2 and (not final or (len(inputs)==len(options) and tiny is not None)),"incomplete inputs")
    body=json.dumps(inputs,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    template=(D/"model_compare.template.html").read_text()
    cm.need(template.count("{{PANEL}}")==1,"template key")
    html=template.replace("{{PANEL}}",body)
    cm.need(not any(t in html for t in ("https:","http:","/Users/","fetch(","eval(","<iframe","XMLHttpRequest")),"not self contained")
    dest=D/"固定流程对照.html"
    dest.write_text(html,encoding="utf8")
    print(dest.name,len(inputs),len(html.encode()),key(dest))
    for cfg in inputs:print(cfg["title"],cfg["n"],cfg["best"]+1,round(100*cfg["agent"]["f"],3))
if __name__=="__main__":build("--final" in sys.argv)
