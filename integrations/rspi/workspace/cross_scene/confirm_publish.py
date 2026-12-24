"""Close follow-up RSPi tasks and check inputs and calls before any cross-arm scoring."""
from monitor_publish import *
from mcp_services.cross_scene.followup import GUIDE,digest,context
from agent_framework.adaptive import plan_goal
from verify_mixed import registration
from collections import Counter
C=D/"confirmation"
TITLES=dict(nextprobe="独立复验接口检查",nextcontrol="新样本固定对照",nextbase="新样本原调度",nextagent="新样本参考调度",nextmix="九类需求合并回测")
def proof(mode):
    check(mode in TITLES,"bad job name")
    rec=load(C/(mode+".json"))
    r=registration(mode,D/"panels"/rec["batch"]/"report")
    check(rec["task"]==r["task"] and rec["reportHash"]==r["report_sha256"],"different follow-up registration")
    return r
def check_context(arc):
    guided=arc.cfg["variant"]=="assisted"
    if not guided:
        check("prompts" not in arc.closed,"guided prompts for original comparator")
        return {}
    check(arc.closed["guide"]==digest(GUIDE),"unexpected contract")
    history=load(pinned(C/"history.json",arc.closed["history"]))
    check(arc.closed["history"]==arc.cfg["history"] and history["n"]==12,"changed reference")
    proof=Counter(); choices=Counter()
    class Prompt:
        def chat(self,msg):
            self.prompt=msg[0]["content"]
            return "{}"
    goal=Prompt()
    plan_goal(goal,"",{})
    for sid in arc.order:
        folder=arc.base/"live"/sid
        calls=load(folder/"planner.json")
        ev=load(pinned(folder/"prompt-evidence.json",arc.closed["prompts"][sid]))
        check(len(calls)==len(ev) and len(ev)>0,"prompt count")
        for j,(a,e) in enumerate(zip(calls,ev)):
            prefix=goal.prompt if j==0 else "从合法候选中选一个工具。只输出JSON对象，字段tool和reason。无精度证据不得宣称最优。"
            extra,kind=context(a["data"],history["f1"])
            want=dict(type=kind,base=digest(prefix),effective=digest(prefix+extra),extra=digest(extra),
                  data=digest(json.dumps(a["data"],ensure_ascii=False,sort_keys=True)),response=digest(a["raw"]))
            check(e==want and e["base"]==a["prompt_sha256"],"actual supplementary message changed")
            proof[kind]+=1
            if kind=="history":
                try:tool=json.loads(a["raw"].strip().removeprefix("```json").removesuffix("```").strip()).get("tool")
                except Exception:tool="invalid"
                choices[str(tool)]+=1
    check(proof["contract"]==len(arc.order),"goal calls missing")
    return dict(calls=dict(proof),decisions=dict(choices),guide_sha256=arc.closed["guide"],history=arc.closed["history"])
def publish(batch):
    arc=Archive(batch).verify()
    name=arc.name;check(name in TITLES,"unregistered follow-up")
    detail=check_context(arc)
    evidence=arc.evidence()
    root=arc.base/"report";root.mkdir(exist_ok=True)
    n=len(arc.order)
    check(evidence["totals"]["questions"]==n and evidence["totals"].get("fixed_verified",0)==arc.cfg["controls_expected"],"missing fixed runs")
    if name=="nextcontrol":check(arc.fixed and arc.mode=="rules" and sum(evidence["fixed"].values())>0,"no fixed comparator")
    else:check(not arc.fixed,"other jobs do not reorder fixed controls")
    info=dict(evidence=evidence,context=detail,variant=arc.cfg["variant"],source=sha(Path(__file__)))
    save(root/"audit.json",info)
    save(root/"evidence.json",evidence)
    arm=arc.mode
    collected=[]
    for order,k in enumerate(arc.order,1):
        v=arc.rows[k]["live"]
        chosen=live(arc.rows[k])[0]
        picked=v.get("intent") or {}
        eligible=v["precheck"][0] if v["precheck"] else []
        collected.append(dict(order=order,id=k,question=arc.catalog[k]["question"],identified=picked.get("task","unknown"),
                operation=picked.get("operation"),request=picked.get("requirement"),status=v["status"],reason=v["reason"],
                eligible=len(eligible),selected=chosen or "",receipt=arc.closed["receipts"][k]))
    csvout(root/"selection.csv",collected)
    csvout(root/"summary.csv",[dict(state=k,count=v) for k,v in arc.status.items()])
    title=TITLES[name];count=Counter(evidence["totals"])
    msg=f'{title}。工作台收到 {n} 条请求，核验 {count["verified"]} 次成果交付，独立固定推理 {count["fixed_verified"]} 次。'
    points=[f'工作台实际调用工具 {count["rpc"]} 次，核验文件 {count["files"]} 件。状态和选模过程按原匿名顺序归档。',
        "下表中的交付表示已核实文件存在。正式按目标交付和像素 F1 均在配对报告中另行核验。"]
    if detail:
        points.append(f'本机逐条完成 {detail["calls"]["contract"]} 次任务判断。双候选时提供历史参考成绩 {detail["calls"].get("history",0)} 次。')
    methods=["在已有 RSPi 项目的独立实验命令中运行。命令复用原有意图规划、候选预检、MCP 工具和产物验证。每条请求的结果与文件摘要都单独核验。"]
    limits=["只作运行验收。原九类数据属于设计参考，新样本才用于独立对照。没有因结果不符自动换样或调整检测阈值。"]
    report="\n\n".join(["# "+title,msg,*points,*methods,*limits,"工作台批次 "+batch])+"\n"
    save_publication(root,batch,msg,points,methods,limits,["summary.csv","selection.csv","evidence.json","audit.json"],report,
         f"原始请求与 {n} 份逐条回执已校验。","遥感 Agent · "+title)
    print(msg)
if __name__=="__main__":publish(sys.argv[1])
