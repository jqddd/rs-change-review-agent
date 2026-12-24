"""Independently verify closed MCP batches, then and only then join truth."""
from setup_tools import *
import csv,re,collections,math
from PIL import Image
import numpy as np
import rasterio
from agent_framework.vision_scene import TASKS
from agent_framework.adaptive import steps,permitted,OUTPUTS,SPECIAL,REQUIRE
from mcp_services.cross_scene.pipeline import check,pinned,task_catalog,validate
from mcp_services.cross_scene.router import LE,WH,SN
GROUP={"primary":"主请求","guard":"反例","transfer":"迁移","extension":"额外操作"}
KIND={"real_labelled":"真实有标注","real_example":"作者真实样例","real_unlabelled":"真实无标注","synthetic":"合成接口样例"}
STATE={"completed":"完成","failed":"失败","needs_input":"需补充输入","needs_review":"待复核","unsupported":"不支持","budget_exhausted":"超预算"}
def readmask(path):
    if Path(path).suffix.lower() in (".tif",".tiff"):
        with rasterio.open(path) as r:
            check(r.count==1,"expected single band")
            return r.read(1)
    with Image.open(path) as f:return np.asarray(f)
def conf(a,b):
    check(a.shape==b.shape and a.ndim==2 and all(np.isin(z,[0,1,255]).all() for z in (a,b)),"binary grid mismatch")
    ok=(a!=255)&(b!=255)
    if not ok.any():raise ValueError("no scored pixels")
    tn,fp,fn,tp=map(int,np.bincount((2*b[ok]+a[ok]).ravel(),minlength=4))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,ignored=int((~ok).sum()))
def score(c):
    t,f,n=c['tp'],c['fp'],c['fn']
    ratio=lambda x,y:x/y if y else None
    return dict(f1=ratio(2*t,2*t+f+n) if t+n else None,iou=ratio(t,t+f+n) if t+n else None,
                precision=ratio(t,t+f),recall=ratio(t,t+n),**c)
def pct(x):return f"{x*100:.2f}%" if x is not None else "—"
def csvout(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def confirm(row,root,q,descriptor,custom):
    folder=root/row["key"]
    result=load(pinned(folder/"result.json",row["checksum"]))
    check(result["key"]==row["key"] and result["batch"]==root.name and result["status"]==row["state"],"record identity")
    check(custom or result["question"]==q["question"],"prompt drift")
    check(result["input_hashes"]==q["pins"] and not result["geometry_verified"],"incorrect input pins")
    validate(q)
    plan=load(folder/"planner.json")
    if plan:
        check(plan[0]["data"]["question"]==result["question"] and set(plan[0]["data"])=={"inputs","question"},"non-blind intent")
        check(all("target" not in p["data"] and "/Users/" not in json.dumps(p["data"].get("inputs",{})) for p in plan),"planner metadata")
        check(plan[0]['mode']==("rules" if descriptor['mode']=="rules" else "qwen-local"),"wrong planner")
    inv=load(folder/"invocations.json") if (folder/"invocations.json").is_file() else []
    check([v['tool'] for v in inv]==[v['tool'] for v in result['calls']],"lost invocation")
    for r in inv:
        if r["tool"]=="rs_select_change_tools" and r["ok"]:
            check(not r["arguments"]["dataset_id"],"benchmark identity supplied")
            d=r["result"]["diagnostics"]
            check(not d["alignment_check_performed"] and not d["geometry_verified"],"geometry declared")
            check(not any(v.get("evaluations") or v.get("reference_evidence") for v in d['candidates']),"test score leak")
    for key,h in result["artifacts"].items():
        p=Path(key).resolve();check(p.is_relative_to(folder),"escaped output");pinned(p,h)
    scene=result.get("scene") or {}
    allcalls=result["calls"]+scene.get("stages",[])
    check(not any("alignment" in r["tool"] or "registration" in r["tool"] for r in allcalls),"forbidden registration operation")
    ds=result["verified_deliveries"];intent=result["intent"] or {}
    detected=intent.get('task',"unknown")
    op=[]
    if ds:
        op=steps(intent)
        for idx,delivery in enumerate(ds):
            tool=delivery["tool"]
            check(tool in result["prechecks"][idx]['candidates'] and permitted(intent,op[idx],tool),"ineligible decision")
            check(any(r['tool']==tool and r["ok"] for r in inv),"missing detector")
            f=delivery['artifacts']
            check(all(path in result["artifacts"] for path in f.values()),"unverified file")
            required=SPECIAL.get(tool,OUTPUTS.get(detected,{"mask_label"}))|{"run_record"}
            if intent["requirement"] in REQUIRE:required.add(REQUIRE[intent["requirement"]][2])
            check(required<=f.keys(),"native output missing")
            if idx>0:
                previous=ds[idx-1]['artifacts']['monitor_state']
                check(previous!=f['monitor_state'] and any(r["tool"]==tool and r["arguments"].get("state_path")==previous for r in inv),"broken monitor hand-off")
        if scene:
            check([r["tool"] for r in scene["stages"]]==["rs_inspect_pair_grid","rs_check_image_quality","rs_review_change_mask","rs_summarize_change_statistics"],"missing workbench steps")
            bound=scene["measurement"];mask=ds[-1]["artifacts"]["mask_label"]
            check(sha(mask)==bound["scope"]["mask_id"] and int(readmask(mask).sum())==bound["changed_pixels"],"inconsistent workbench measurement")
    return result,allcalls
def summarize(root,do_buildings=False,write=True):
    meta=load(root/"run.json");transport=load(root/"transport.json")
    check(meta["batch"]==root.name==transport["batch"] and meta["mode"]==transport["mode"],"transport drift")
    source=D/"protocol"/meta['catalog'];seal=load(pinned(source/"sealed.json",meta["panel_hash"]))
    requests=task_catalog(meta["catalog"]);custom=transport["custom"]
    check(transport["server"]=="rs_cross_scene_workbench" and "analyze_request" in transport['tools'],"wrong server")
    expected={k for k,v in requests.items() if transport['group']=="all" or v["group"]==transport["group"]}
    got=set(x["key"] for x in transport["receipts"])
    if transport['group'] in ("all","primary"):check(got==expected,"partial run")
    check(len(got)==len(transport["receipts"]),"duplicate")
    verified={r["key"]:confirm(r,root,requests[r["key"]],meta,custom) for r in transport["receipts"]}
    answers=load(pinned(source/"answers.json",seal["answers"]))
    rows=[]
    for k,(r,calls) in verified.items():
        a=answers[k]
        ds=r["verified_deliveries"];i=r["intent"] or {}
        same=i.get("task")==a["task"] and i.get("requirement")==a["requirement"] and i.get("operation")==a["operation"]
        if a["task"]=="unknown" or a["requirement"]=="unsupported":same=i.get("task")==a["task"] and r["status"] in a["accepted"]
        executed=bool(ds) and len(ds)==(2 if a["operation"]=="chain" else 1)
        correct=executed and same and not custom
        s=None
        if correct and "target" in a and (do_buildings or a["task"]!="T01"):
            mask=ds[-1]["artifacts"]["mask_label"]
            pred=readmask(mask)
            label=readmask(pinned(Path(a["target"]),a["target_sha256"]))
            s=score(conf(pred,label))
        rows.append(dict(key=k,task=a["task"] if not custom else i.get("task","unknown"),name=TASKS.get(a["task"] if not custom else i.get("task","unknown"),"未识别"),
            group=a["group"] if not custom else "用户提问",source=a["source"],kind=a["kind"],question=r["question"],detected=i.get("task","unknown"),
            exact_intent=same if not custom else None,verified=bool(ds),correct_delivery=correct,success=r["status"]=="completed" and correct,
            eligible=[p["candidates"] for p in r["prechecks"]],tools=[d['tool'] for d in ds],status=r['status'],reason=r["reason"],
            checks=r["scene_status"],expected_status=r["status"] in a["accepted"],seconds=r["wall_seconds"],n_calls=len(calls),n_artifacts=len(r["artifacts"]),
            binary_score=s,target_available="target" in a,raw_report=str(root/k/"result.json"),sha256=sha(root/k/"result.json"),
            delivery=[d["summary"] for d in ds]))
    rows.sort(key=lambda r:(list(GROUP).index(r["group"]) if r['group'] in GROUP else 9,r["task"],r["key"]))
    prime=[r for r in rows if r["group"]=="primary"]
    guards=[r for r in rows if r["group"]=="guard"]
    facts=dict(requests=len(rows),primary=len(prime),guard=len(guards),n_calls=sum(r["n_calls"] for r in rows),
        seconds=sum(r["seconds"] for r in rows),n_artifacts=sum(r["n_artifacts"] for r in rows),
        primary_counts=collections.Counter(r["status"] for r in prime),actual_primary=sum(r["verified"] for r in prime),
        exact_intent=sum(r['exact_intent'] for r in prime),task_hit=sum(r["task"]==r["detected"] for r in prime),
        verified_primary=sum(r["correct_delivery"] for r in prime),accepted_primary=sum(r["success"] for r in prime),
        real_inputs=sum(r["kind"]!="synthetic" for r in prime),real_executions=sum(r["kind"]!="synthetic" and r["correct_delivery"] for r in prime),
        scored_primary=sum(r["binary_score"] is not None for r in prime),meaningful_primary=sum((r["binary_score"] or {}).get("f1") is not None for r in prime),
        multi_primary=[r["task"] for r in prime if any(len(v)>1 for v in r["eligible"])],guard_stop=sum(not r["verified"] and r["expected_status"] for r in guards),
        guard_inference=sum(r["verified"] for r in guards))
    if write:publish(root,meta,rows,facts)
    return facts,rows
def publish(root,meta,rows,f):
    base=root/"report"
    base.mkdir(exist_ok=True)
    mode="本机 Qwen" if meta["mode"]=="local" else "离线规则诊断"
    lines=[dict(分组=GROUP.get(r["group"],r["group"]),任务=r["task"],目标=r["name"],中文请求=r["question"],数据=r["source"],
             类型=KIND[r["kind"]],识别=r["detected"],执行工具=" → ".join(r["tools"]) or "无",状态=STATE.get(r["status"],r["status"]),
             运行原因=r["reason"],候选数="→".join(str(len(q)) for q in r["eligible"]),调用数=r["n_calls"],核验文件数=r['n_artifacts'],
             耗时秒=round(r["seconds"],3),二值F1=pct((r["binary_score"] or {}).get("f1")),证据编号=r["key"]) for r in rows]
    csvout(base/"summary.csv",lines)
    save(base/"audit.json",dict(run=meta,summary=f,transport_sha256=sha(root/"transport.json")))
    save(base/"evidence.json",rows)
    multi="、".join(f["multi_primary"]) or "无"
    if f['primary']:
        msg=f'{mode}完成 {f["primary"]} 类主请求检查。{f["verified_primary"]} 类按目标产出了可核验结果，{f["accepted_primary"]} 类自动完成，其中的待复核项单独列出。'
        msg=msg.replace(" 类自动完成，其中的待复核项单独列出。"," 类自动完成。")
        observations=[f'主请求中，{f["task_hit"]} 条任务类型识别正确，{f["exact_intent"]} 条同时满足操作和输出要求。多候选任务为 {multi}。',
            f'{f["real_inputs"]} 类输入来自真实观测或作者公开样例，{f["real_executions"]} 类按请求得到结果。{f["scored_primary"]} 类已与二值标注比对，{f["meaningful_primary"]} 类样本含正例，可报告二值 F1。']
    else:
        r=rows[0];msg=f'{mode}已归档 {len(rows)} 次请求。{r["name"]}处理状态为{STATE[r["status"]]}。'
        observations=[r["question"],"、".join(r["tools"]) or r["reason"][:110]]
    if f["guard"]:observations.append(f'{f["guard"]} 条反例中，{f["guard_stop"]} 条按预期停止。{f["guard_inference"]} 条产生了不应产生的推理结果。')
    issues=[r["task"]+" "+STATE[r["status"]] for r in rows if r["group"]=="primary" and not r["success"]]
    if issues:observations.append("需要区分处理的主任务有 "+"，".join(issues)+"。")
    limitations=["主请求每类一条。不能将这组覆盖检查解释为真实用户成功率，也不能合并不同任务的 F1。",
       "合成样例只验证接口。二值指标仅评价变化范围，不能代替语义地类、灾损分级或显著性精度。",
       "未进行独立几何核验。农业监测和历史断点共用同一作者样点。每个任务保留原生输出约束。"]
    if mode=="离线规则诊断":limitations.append("本批只用规则解析中文，不能作为本机语言模型的实测表现。")
    warnings={"T13":"IRG-McS 缺少 MATLAB 及适用本机的图割扩展。","T17":"普通最近邻距离不能代表显著性检验。","T01":"全空或全满预测可以核验文件，仍需人工判断。"}
    text=["# RSPi 多任务核验",msg,*observations,"## 各项结果","|分组|目标|输入|模型或工具|状态|二值 F1|","|---|---|---|---|---|---|"]
    for r in rows:
        text.append("|"+"|".join([GROUP.get(r["group"],r["group"]),r["task"]+" "+r["name"],r["source"]+" · "+KIND[r["kind"]],
                     " → ".join(t.removeprefix("rs_") for t in r["tools"]) or "—",STATE[r["status"]],pct((r["binary_score"] or {}).get("f1"))])+"|")
    text.extend(["## 边界",*["- "+s for s in limitations+list(warnings.values())],"## 运行记录"])
    for r in rows:
        text.extend(["### "+r["key"]+"  "+r["question"],f'状态为{STATE[r["status"]]}。核验了 {r["n_artifacts"]} 个 MCP 文件。',r["reason"][:160],*r["delivery"],""])
    (base/"report-detail.md").write_text("\n\n".join(text[:2+len(observations)])+"\n\n"+"\n".join(text[2+len(observations):])+"\n")
    artifacts=["summary.csv","audit.json","evidence.json","report-detail.md"]
    payload=dict(title=f'遥感多任务链路 · {mode} · {len(rows)} 条',summary=msg,methods=["RSPi 离线入口按中文请求进行意图判断、输入检查、候选筛选、真实工具调用与产物核验。","适用的建筑 256 像素样本另走工作台网格、质量、掩膜复核和统计。其他任务按各自输出检查。"],
         findings=[dict(status="observed",text=t,assets=["summary.csv","report-detail.md"]) for t in observations],limitations=limitations,
         verification=f'共核对 {f["n_calls"]} 次底层调用及 {f["n_artifacts"]} 个返回文件的校验记录。已检查目标、输入、输出和状态衔接。批次 {root.name}。')
    save(base/"publication.json",dict(batch=root.name,count=len(rows),message=msg,report=payload,artifacts=artifacts,digests={k:sha(base/k) for k in artifacts}))
if __name__=="__main__":
    if not re.fullmatch("[0-9a-f]{16}",sys.argv[1]):raise ValueError("run")
    print(summarize(D/"runs"/sys.argv[1],(D/"metrics/closed-study.json").exists())[0])
