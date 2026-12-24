"""Verify the actual requests, usage and local MCP deliveries before publication."""
from monitor_publish import *
from ds_audit import DeepSeekArchive
from ds_client import request
import ds_relay as relay
from mcp_services.cross_scene.followup import digest,context,GUIDE
from verify_mixed import registration
from collections import Counter
from pathlib import Path
TITLES={"dsprobe":"九类接口验收","dsfresh":"五类新图改进调度","dsmix":"九类混合需求回测","dsbase":"五类新图原调度"}
B=relay.BASE
def verify(b):
    arc=DeepSeekArchive(b).verify()
    check(arc.release==load(B/"lock.json")["release"] and arc.name in TITLES,"unapproved release")
    spec=relay.inputs();total,known=relay.history()
    led=Counter();details=Counter();served=Counter()
    guided=arc.name!="dsbase"
    history=load(D/"confirmation/history.json")["f1"]
    check(arc.cfg["history"]==arc.closed["history"] and arc.closed["guide"]==(digest(GUIDE) if guided else None),"bad guidance")
    for k in arc.order:
        folder=arc.base/"live"/k
        rows=load(folder/"planner.json")
        ev=load(pinned(folder/"prompt-evidence.json",arc.closed["prompts"][k]))
        check(len(rows)==len(ev) and rows,"missing prompt records")
        for i,(prompt,record) in enumerate(zip(rows,ev)):
            data=prompt["data"];raw=prompt["raw"]
            system=spec["task" if i==0 else "choose"]
            bonus,typ=context(data,history) if guided else ("","unchanged")
            if i and data["features"]:
                # JSON in planner.json is sorted. Use actual before/after order of the native RPC.
                profile=next(v["result"]["diagnostics"] for v in load(folder/"invocations.json") if v["tool"]=="rs_analyze_image_pair")
                actual={t:{k:v for k,v in profile[t]["features"].items() if isinstance(v,(int,float))} for t in ("before","after")}
                check(actual==data["features"],"changed numeric field")
                data["features"]=actual
            uid,body=relay.make_payload(spec,request(arc.name,k,i,system+bonus,data))
            bill=known[uid]
            check(prompt["mode"]=="deepseek" and prompt["prompt_sha256"]==digest(system) and
                raw==bill["raw"] and bill["request"]==relay.sha(body) and bill["response"]==digest(raw),"different provider or result")
            check(record["bill"]=={k:v for k,v in bill.items() if k!="raw"} and record["base"]==digest(system)
                and record["effective"]==digest(system+bonus) and record["type"]==typ and record["response"]==digest(raw),"bad receipt")
            check(bill["model"]==relay.MODEL and bill["upper"]==bill["hits"]*4+bill["misses"]*200+bill["output"]*800
                and bill["hits"]+bill["misses"]==bill["input"] and 0<=bill["output"]<=180,"invalid charge")
            led.update({key:bill[key] for key in ("input","output","hits","misses","upper")})
            led.update(dict(restored=int(record["restored"]),api=1));details[typ]+=1;served[bill["served"]]+=1
    check(arc.closed["billing"]==dict(led) and total<=relay.LIMIT and led["api"]==arc.totals["planner"],"budget mismatch")
    check(set(k for k in known if k.startswith(arc.name+"-"))=={arc.name+"-"+key+"-"+str(n) for key in arc.order
         for n in range(len(load(arc.base/"live"/key/"planner.json")))},"extra or missing calls")
    return arc,dict(usage=dict(led),served=dict(served),context=dict(details),job=arc.name)
def proof(name):
    req=load(B/(name+".json"))
    info=registration(name,D/"panels"/req["batch"]/"report")
    check(info["task"]==req["task"] and info["report_sha256"]==req["reportHash"],"registration mismatch")
    return info
def publish(batch):
    arc,info=verify(batch);name=arc.name
    proofdata=arc.evidence()
    folder=arc.base/"report";folder.mkdir(exist_ok=True)
    save(folder/"evidence.json",proofdata);save(folder/"audit.json",info)
    table,metrics,_=counters(arc,arc.answers())
    csvout(folder/"selection.csv",table);csvout(folder/"summary.csv",metrics["by_domain"])
    n=len(arc.order);cnt=info["usage"]
    title="DeepSeek Flash · "+TITLES[name]
    msg=f'{title}。{n:,} 条请求中按目标交付 {metrics["correct_delivery"]} 条，其中 {metrics["automatic"]} 条无需复核。'
    points=[f'实际获得 {cnt["api"]:,} 次 API 回复，其中候选选择 {cnt["api"]-n} 次，完成本机工具调用 {metrics["mcps"]:,} 次。',
        f'成功请求记录输入 {cnt["input"]:,}、输出 {cnt["output"]:,} tokens。按高峰单价估算至多 {cnt["upper"]/1e8:.4f} 元。总额度还包括未确认的预留。']
    how=["按已登记的匿名顺序处理。语言模型只接收公开测试文本、必要的工具说明和匿名数值。原始数据、检测和产物核验留在本机。"]
    limits=["本组是追加的语言模型对照。按目标交付包含有效结果待复核的请求。像素成绩和共同支持集合见单独的配对报告。"]
    body="\n\n".join(["# "+title,msg,*points,*how,*limits,"工作台批次 "+batch])+"\n"
    save_publication(folder,batch,msg,points,how,limits,["summary.csv","selection.csv","evidence.json","audit.json"],body,
        f"核对了 {n:,} 条请求、官方回复用量与本机输出。",title)
    print(msg,flush=True)
def pilot():
    info=proof("dsprobe")
    arc,stats=verify(info["batch"])
    check(len(arc.order)==9 and arc.totals["verified"]>0 and len({v["task"] for v in arc.answers().values()})==9,"pilot incomplete")
    for k in arc.order:
        folder=arc.base/"live"/k
        calls=load(folder/"planner.json")
        check(all(isinstance(json.loads(c["raw"]),dict) for c in calls),"invalid model response")
        check(all(item["bill"]["finish"]=="stop" for item in load(folder/"prompt-evidence.json")),"incomplete response")
        check(all(c["ok"] for c in load(folder/"invocations.json")),"probe RPC failed")
    report=dict(valid=9,web=info,stats=stats,seal=arc.closed["seal"],delivery=counters(arc,arc.answers())[1])
    p=B/"pilot-ok.json"
    if not p.exists():save(p,report)
    check(load(p)==report,"changed pilot")
    print("accepted",stats,report["delivery"]["correct_delivery"])
if __name__=="__main__":
    if sys.argv[1]=="pilot":pilot()
    else:publish(sys.argv[1])
