"""Read and verify model calls and grids after closure. No reference labels used here."""
from monitor_publish import save_publication,csvout
from mcp_services.cross_scene.fixed_building import D,P,NAME,LE,TILES,HASH,MAC,WEIGHT,load,save,pinned,sha,check,catalogue,check_call
from verify_mixed import registration
from collections import Counter
from pathlib import Path
import re,sys
def raw(batch):
    check(re.fullmatch(r"[a-f0-9]{16}",batch),"bad batch")
    base=D/"panels"/batch
    tr=load(base/"transport.json");receipt=tr["receipt"]
    check(tr["batch"]==batch==receipt["batch"] and tr["experiment"]==receipt["name"]==NAME and
          tr["server"]=="rs_cross_scene_workbench" and tr["tool"]=="run_monitoring_panel","wrong connection")
    check(tr["release"]==load(P/"lock.json")["release"],"release drift")
    spec=load(pinned(P/"release.json",tr["release"]))
    for f,h in spec["files"].items():pinned(Path(f),h)
    seal=spec["monitoring"][NAME]
    cfg=load(pinned(D/"protocol/tinyfixed.job.json",seal))
    items=catalogue(cfg);pinned(MAC/WEIGHT,HASH)
    closed=load(pinned(base/"closed.json",receipt["sha256"]))
    check(receipt["seal"]==closed["seal"]==seal and closed["name"]==NAME and closed["weight"]==HASH and closed["batch"]==batch,"changed seal")
    check(set(closed["receipts"])==set(items) and receipt["count"]==len(items),"coverage")
    check(closed["windows"]==cfg["windows"] and closed["sizes"]==cfg["sizes"],"unexpected window count")
    rows={}
    for i,(k,(arm,e)) in enumerate(items.items(),1):
        h=closed["receipts"][k]
        record=load(pinned(base/"records"/(k+".json"),h))
        folder=base/"fixed"/k
        calls=load(pinned(folder/"invocations.json",record["manifest"]))
        check(len(calls)==1,"repeated model attempts")
        checked=check_call(folder,e,calls[0])
        check(record==dict(id=k,cohort=arm,**checked),"different official model result")
        check(load(base/"decisions"/(k+".json"))==dict(id=k,cohort=arm,record=h),"receipt changed")
        rows[k]=record
        if i%200==0:print("validated",i,len(items),flush=True)
    return base,closed,rows
def publish(batch):
    base,closed,rows=raw(batch);folder=base/"report";folder.mkdir(exist_ok=True)
    tally=Counter(r["tool"] for r in rows.values())
    check(tally=={LE:1051,TILES:508},"unexpected tool calls")
    files=sum(len(r["files"]) for r in rows.values())
    windows=sum(r["windows"] for r in rows.values())
    check(windows==3083,"wrong number of forwards")
    csvout(folder/"selection.csv",[dict(order=i,id=k,cohort=r["cohort"],side=r["side"],tool=r["tool"],windows=r["windows"],
        mask_sha256=r["files"][r["mask"]],seconds=r["seconds"],record=closed["receipts"][k]) for i,(k,r) in enumerate(rows.items(),1)])
    csvout(folder/"summary.csv",[dict(arm=m,n=sum(1 for r in rows.values() if r["cohort"]==m),windows=v)for m,v in closed["windows"].items()])
    evidence=dict(batch=batch,seal=closed["seal"],weight=HASH,receipt=sha(base/"closed.json"),windows=windows,tool_counts=dict(tally),
              calls=len(rows),files=files,seconds=closed["seconds"])
    save(folder/"audit.json",dict(evidence=evidence,grids=closed["sizes"],windows=closed["windows"],verified=sha(Path(__file__))))
    save(folder/"evidence.json",evidence)
    msg="两批混合需求共 1,559 对图，固定使用同一个建筑专用模型，所有同网格变化图均已核验。"
    points=["在 1,051 对原生 256 像素图上直接运行。另有 508 对 512 像素图，原位切成四块后推理并拼回。共执行 3,083 个窗口。"]
    how=["按两份原始清单的同一顺序执行。模型只收到已核验的输入。逐块核对两个时相像素、有效区和拼接结果。"]
    limits=["用户目标不含建筑单项。本对照只检验固定工具与实际需求错配的代价。切块增加推理量，二值图无法代替语义分类等输出。"]
    body="\n\n".join(["# 固定单模型的混合任务对照",msg,*points,*how,*limits,"工作台批次 "+batch])+"\n"
    save_publication(folder,batch,msg,points,how,limits,["summary.csv","selection.csv","evidence.json","audit.json"],body,
        f"复核 {files:,} 个本地文件，模型权重和所有输出均通过 SHA-256 核验。","变化监测 · 固定 TinyCD 补充对照")
    print(msg)
def proof():
    rec=load(P/(NAME+".json"))
    web=registration(NAME,D/"panels"/rec["batch"]/"report")
    check(rec["task"]==web["task"] and rec["reportHash"]==web["report_sha256"],"registration mismatch")
    return web
if __name__=="__main__":publish(sys.argv[1])
