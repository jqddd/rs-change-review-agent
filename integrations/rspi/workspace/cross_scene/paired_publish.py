"""Recheck raw calls and write a native RSPi activity receipt without reading labels."""
from monitor_publish import *
from mcp_services.cross_scene.paired import ARMS
from mcp_services.cross_scene.followup import digest,context,GUIDE
from agent_framework.adaptive import plan_goal
from collections import Counter
from verify_mixed import registration

P=D/"paired"
TITLES={"guideonly":"新图仅补充产物说明","memoryonly":"新图仅补充历史成绩",
        "joinedbase":"九类同序原调度","joinedrule":"九类同序关键词"}
def proof(name):
    check(name in ARMS,"wrong experiment")
    rec=load(P/(name+".json"))
    web=registration(name,D/"panels"/rec["batch"]/"report")
    check(rec["task"]==web["task"] and rec["reportHash"]==web["report_sha256"],"different published result")
    return web
def extra_prompts(arc):
    name=arc.name
    mode=ARMS[name];cfg=arc.cfg;closed=arc.closed
    check(mode==cfg["variant"] and not arc.fixed,"wrong role")
    if mode in ("rules","original"):
        check("prompts" not in closed and "guide" not in closed and "history" not in closed,"supplementary information leaked")
        return {}
    class Test:
        def chat(self,messages):
            self.prefix=messages[0]["content"]
            return "{}"
    blank=Test();plan_goal(blank,"",{})
    proof=Counter()
    scores=load(D/"confirmation/history.json")["f1"]
    expected_guide=digest(GUIDE) if mode=="guide" else None
    expected_memory=sha(D/"confirmation/history.json") if mode=="memory" else None
    check(closed["guide"]==expected_guide and cfg["history"]==closed["history"]==expected_memory,"wrong variant")
    check(set(closed["prompts"])==set(arc.order),"missing prompt receipts")
    for k in arc.order:
        folder=arc.base/"live"/k
        events=load(pinned(folder/"prompt-evidence.json",closed["prompts"][k]))
        logs=load(folder/"planner.json")
        check(len(logs)==len(events) and bool(logs),"missing calls")
        for at,(item,event) in enumerate(zip(logs,events)):
            prefix=blank.prefix if not at else "从合法候选中选一个工具。只输出JSON对象，字段tool和reason。无精度证据不得宣称最优。"
            extra,kind=context(item["data"],scores)
            if (not at and mode=="memory") or (at and mode=="guide"):extra,kind="","unchanged"
            want=dict(type=kind,base=digest(prefix),effective=digest(prefix+extra),extra=digest(extra),
               data=digest(json.dumps(item["data"],ensure_ascii=False,sort_keys=True)),response=digest(item["raw"]))
            check(want==event and event["base"]==item["prompt_sha256"],"different information used")
            proof[kind]+=1
    check(proof["contract"]==(len(arc.order) if mode=="guide" else 0),"contract exposure")
    if mode=="guide":check(proof["history"]==0,"history leakage")
    return dict(prompts=dict(proof),guide=expected_guide,history=expected_memory)
def publish(batch):
    arc=Archive(batch).verify()
    check(arc.release==load(P/"lock.json")["release"],"unregistered release")
    name=arc.name
    extra=extra_prompts(arc)
    evidence=arc.evidence()
    n=len(arc.order);c=Counter(evidence["totals"])
    check(c["questions"]==n and not c["fixed_verified"],"evidence mismatch")
    rows=[]
    for i,k in enumerate(arc.order,1):
        r=arc.rows[k]["live"]
        candidates=r["precheck"][0] if r["precheck"] else []
        intent=r.get("intent") or {}
        rows.append(dict(order=i,id=k,question=arc.catalog[k]["question"],task=intent.get("task","unknown"),
               operation=intent.get("operation"),requirement=intent.get("requirement"),
               eligible=len(candidates),tool=live(arc.rows[k])[0] or "",state=r["status"],reason=r["reason"],
               receipt=arc.closed["receipts"][k]))
    folder=arc.base/"report";folder.mkdir(exist_ok=True)
    csvout(folder/"selection.csv",rows)
    csvout(folder/"summary.csv",[dict(status=k,n=v) for k,v in arc.status.items()])
    save(folder/"evidence.json",evidence);save(folder/"audit.json",dict(calls=extra,evidence=evidence))
    title=TITLES[name]
    msg=f'{title}，逐条执行 {n:,} 个请求，实际交付 {c["verified"]} 份已检查文件的结果。'
    points=[f'核验 {c["rpc"]:,} 次工具调用、{c["files"]:,} 个文件。交付按任务和产物匹配情况另外计分。']
    if extra:
        p=Counter(extra["prompts"])
        points.append(f'本机判断目标 {n:,} 次。补充产物说明 {p["contract"]} 次，提供历史成绩 {p["history"]} 次。')
    how=["在原工作台项目中按登记顺序执行，调用原有意图判断、候选预检、检测及输出核验。"]
    limits=["仅作执行核验。相同问题的其他组及影像精度在对应对照完成后再合并。"]
    body="\n\n".join(["# "+title,msg,*points,*how,*limits,"工作台批次 "+batch])+"\n"
    save_publication(folder,batch,msg,points,how,limits,["summary.csv","evidence.json","audit.json","selection.csv"],body,
        f"原始输入和 {n:,} 条执行记录已经逐条核验。","遥感 Agent · "+title)
    print(msg)
if __name__=="__main__":publish(sys.argv[1])
