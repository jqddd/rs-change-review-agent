"""Read-only verifier and RSPi publication for the global quota experiment."""
from evidence import *
from score import stats,outcomes,write_table
from paired import Paired,coordinates
from describe import pct,count,table,interval,errdelta
from audit import raw_batches
from mcp_services.scene_c.coverage_policy import covered
from figure import render_distribution
import re

def verify(batch):
    check(re.fullmatch(r"[0-9a-f]{16}",batch),"bad identity")
    seal=frozen()
    folder=D/"shared"/batch
    f=folder/"execution.json"
    order_file=folder/"first-pass.order"
    run,lock=load(f),load(order_file)
    policy=run["policy"]
    key="pool_uncertain_8" if policy=="half" else f"pool_{policy}_2"
    check(run["batch"]==lock["batch"]==batch and policy==lock["policy"] and run["config"]==PIN and
          lock["archive"]==CFG["archives"]["test"]["sha256"] and run["order_sha256"]==digest(order_file),
          "invalid batch seals")
    expected_lib=digest(D/"library.json") if policy=="knn" else ""
    check(lock["memory_pin"]==expected_lib,"validation library changed")
    lib=load(D/"library.json")["sizes"]["64"]
    with np.load(D/"first_pass.npz",allow_pickle=False) as a:
        x,ok,keys=a["x"],a["ok"],list(a["keys"])
    check(np.array_equal(ok,lock["ok"]) and np.allclose(x,lock["first_pass"],rtol=1e-12,atol=1e-12)
          and lock["keys"]==keys and len(run["cases"])==ok.size,"primary drift")
    balanced=policy=="balanced"
    quota=8 if policy=="half" else 2
    method="uncertain" if policy=="half" else policy
    take=covered(x,ok,keys) if balanced else choose(x,ok,keys,method,quota,lib,pooled=True)
    if balanced:
        supplementary=load(D/"coverage-results.json")
        check(supplementary["decision_pin"]==digest(D/"coverage-decisions.npz") and
              supplementary["policy"]==digest(S/"mcp_services/scene_c/coverage_policy.py"),"changed supplement")
    with np.load(D/"decisions.npz",allow_pickle=False) as masks:
        expected=np.load(D/"coverage-decisions.npz",allow_pickle=False)[key] if balanced else masks[key]
        check(np.array_equal(take,expected) and np.flatnonzero(take.ravel()).tolist()==lock["selection"],
              "live selection mismatch")
        fixed=masks["fixed_2"]
        if policy=="half":fixed=masks["all"]
    check(run["reviews"]==int(take.sum())==128*quota==lock["capacity"] and run["detectors"]==int(ok.sum()),"call count mismatch")
    groups=raw_batches(run["transport"])
    by_case={}
    for group,items in groups.items():
        case=items[0][1]
        check(group.startswith("shared_") and len({i[1] for i in items})==1 and case not in by_case,"mixed group")
        by_case[case]=items
    check(set(by_case)==set(keys),"unexpected transport")
    t=order_file.stat().st_mtime_ns
    before=[]; after=[]; stats_rows=[]
    for j in range(len(ok)):
        ref,z,h=receipt("test",j+1)
        check(h==seal["receipts"][j],"reference changed")
        with np.load(z,allow_pickle=False) as e:p,m=e["primary"],e["final"]
        for i,old in enumerate(ref["cases"]):
            k=j*16+i
            row=run["cases"][k]
            check(row["identity"]==old["identity"]==lock["inputs"][k] and row["case"]==keys[k]
                  and old["meta"]==row["meta"] and old["reason"]==row["reason"],"unbound input")
            validate_calls(row,bool(ok[j,i]),bool(take[j,i]))
            items=by_case[row["case"]]
            check([a[2] for a in items]==[c["tool"] for c in row["first"]+row.get("second",[])],"missing raw call")
            for seq,_,tool,stamp in items[:len(row["first"])]:
                check(stamp<=t,"premature commitment")
                before.append(seq)
            for seq,_,tool,stamp in items[len(row["first"]):]:
                check(stamp>=t,"late commitment")
                after.append(seq)
            if ok[j,i]:
                check(mask_hash(p[i]>.5)==row["primary"]["mask_sha256"]==old["primary"]["mask_sha256"],
                      "primary mask changed")
            if take[j,i]:
                check(row.get("fallback")==old.get("fallback"),"fallback drift")
                rk="primary" if row.get("fallback") else "secondary"
                check(mask_hash(m[i])==row[rk]["mask_sha256"]==old[rk]["mask_sha256"],"secondary mask drift")
            stats_rows.append(dict(case=row["case"],valid=int(ok[j,i]),selected=int(take[j,i]),
                      primary_ms=round(row["primary_ms"],3),secondary_ms=round(row.get("secondary_ms",0),3),
                      mcp_before=items[0][0],mcp_review=items[len(row["first"])][0] if take[j,i] else "",
                      mask=row.get("secondary",row.get("primary",{})).get("mask_sha256","")))
    check(max(before)<min(after) and sorted(before+after)==list(range(1,run["total_calls"]+1)),"tool order")
    print("Fresh first pass, rank, output masks and actual MCP order verified",len(before),len(after))
    # Only after selection and mask equivalence verification, consult the scored counts.
    results=load(D/"results.json")
    recheck=supplementary if balanced else load(D/"resampled.json")
    check(results["freeze_sha256"]==digest(D/"freeze.json") and results["counts_sha256"]==digest(D/"counts.npz")
          and recheck["source"]==digest(D/"results.json"),"scores changed")
    counts=np.load(D/"counts.npz",allow_pickle=False)
    base,mean=counts["base"],counts["mean"]
    output=outcomes(base,mean,take)
    measured=stats(base,output,counts["gt"],ok,take)
    check(measured==(supplementary["metrics"] if balanced else results["metrics"][key]),"pooled aggregate mismatch")
    ref=outcomes(base,mean,fixed)
    delta=Paired(coordinates(len(ok))).compare(ref,output)
    exposure=take.sum(axis=1)
    timings=dict(utc=now(),policy=policy,batch=batch,order=digest(order_file),execution=digest(f),
        transport=run["transport"],primary_calls=int(ok.sum()),reviews=int(take.sum()),mcp_calls=run["total_calls"],
        protocol_stage1=len(before),protocol_stage2=len(after),mask_mismatch=0,selection_mismatch=0,
        parents=int(len(ok)),unreviewed=int((exposure==0).sum()),distribution=exposure.tolist(),
        primary_s=run["primary_s"],total_s=run["seconds"])
    save(folder/"audit.json",timings)
    write_table(folder/"timings.csv",stats_rows)
    assessment=dict(measured=measured,point_comparison=delta,
        bootstrap={u:{k:v for k,v in recheck[u].items() if k.startswith(key+" vs ")} for u in ["geo3km","scene"]},
        audit_sha256=digest(folder/"audit.json"),freeze=results["freeze_sha256"],counts=results["counts_sha256"])
    if policy=="half":
        sensitivity=load(D/"sensitivity.json")
        check(sensitivity["source"]==digest(D/"results.json"),"stale comparison")
        assessment["bootstrap"]=sensitivity["high_quota"]
        assessment["reference"]="all"
    save(folder/"evidence.json",assessment)
    render_distribution(folder/"comparison.png",exposure,policy,measured,delta)
    if policy=="half":
        from half_report import publish_half
        publish_half(batch,folder,results,timings,assessment)
    else:
        report(batch,folder,results,timings,assessment)

def report(batch,folder,results,timing,evidence):
    names=dict(uncertain="低置信优先",area="变化面积优先",knn="经验库近邻",balanced="逐图保留一次")
    policy=timing["policy"]
    name=names[policy]
    key="pool_uncertain_8" if policy=="half" else f"pool_{policy}_2"
    r=evidence["measured"]
    diff=evidence["point_comparison"]
    m=results["metrics"]
    rows=[("TinyCD 直出",m["base"]),("每图固定位置",m["fixed_2"]),("每图低置信",m["uncertain_2"]),
          ("整批"+name,r),("全量复核",m["all"])]
    write_table(folder/"summary.csv",[dict(策略=k,复核次数=v["reviews"],TP=v["TP"],FP=v["FP"],
                FN=v["FN"],错误合计=v["errors"],F1=v["f1"],IoU=v["iou"]) for k,v in rows])
    msg=f"整批{name}复核 256 个窗口，比逐图固定位置{errdelta(diff['saved'])} 个像素。F1 为 {pct(r['f1'])}，有 {timing['unreviewed']} 幅没有二次复核。"
    ci=evidence["bootstrap"]["scene"][key+" vs fixed_2"]
    comparison="pool_uncertain_2" if policy!="uncertain" else "uncertain_2"
    label="整批低置信" if policy!="uncertain" else "逐图低置信"
    relation=evidence["bootstrap"]["geo3km"][key+" vs "+comparison]
    sign="含零，不能确定优劣" if relation["error_ci"][0]<=0<=relation["error_ci"][1] else "未跨零"
    limitations=["需要等候全批初检。未选中的有效窗口保留 TinyCD 初检。",
                 ("逐图保留一次是查看主实验后提出的补充探索，只能用作新数据验证的候选。" if policy=="balanced"
                  else "不能保证每幅都有二次复核。属于同域补充复验。规则在计分前已固定，限额实跑在查看候选计分后开展。"),
                 "未做独立配准核验，仅报告公开数据原网格估计。不调用语言模型。"]
    artifacts=["summary.csv","audit.json","timings.csv","evidence.json","comparison.png"]
    methods=["工作台对已登记的 128 对 LEVIR-CD 公开图重新运行输入网格、质量检查与 TinyCD。6 个窗口因纹理不足排除。",
       "先完成全部 2,042 个有效窗口的初检。按优先级保存至多 256 个候选，写入整批选片记录后才执行 256 次 SNUNet-C16。两路概率均值大于 0.5 时判为变化。复用工作台复核与统计。",
       {"uncertain":"按初检概率处于 [0.4, 0.6] 的像素数降序。",
        "knn":"用验证集 64 幅、1,023 个有效历史窗口，将 5 种初检特征对数压缩和标准化，按最近 32 个旧窗口的平均净纠错量排序。建立经验库需要额外历史评估与标签。",
        "balanced":"每幅先给低置信像素最多的窗口一次复核。其余 128 次在全批剩余窗口上按同一分数分配。该方案属于看到主实验结果后增加的探索。",
        "area":"按 TinyCD 预测变化像素数降序。"}[policy],
       "每次重抽母图或地理组后重新分配整批额度，共 5,000 次，验证集固定。"]
    payload=dict(title=f"Scene C 整批调度 · {name} · {batch[-6:]}",
        summary=msg+"\n\n"+table(rows)+"\n\n整批调度和每图最多两次是两种约束。此处只固定整批总数。",
        findings=[dict(text=f"相对逐图固定位置，净纠错的母图重抽 95% 区间为 {interval(ci['error_ci'])} 个像素。",
                       status="inferred",assets=["evidence.json"]),
                  dict(text=f"相对{label}，净纠错为 {relation['saved']:+,} 像素，地理组重抽区间为 {interval(relation['error_ci'])}，{sign}。",
                       status="inferred",assets=["summary.csv"]),
                  dict(text=f"有 {128-timing['unreviewed']} 幅获得复核，最多一幅得到 {max(timing['distribution'])} 次。",
                       status="observed",assets=["timings.csv","audit.json"])],
        methods=methods,verification=f"批次 {batch}。核对 {timing['mcp_calls']:,} 次底层工具调用的顺序与掩膜指纹，选片与计分前冻结的方案一致。用时 {timing['total_s']:.1f} 秒，包含首轮模型启动与排队开销。",
        limitations=limitations)
    save(folder/"publication.json",dict(batch=batch,count=128,report=payload,message=msg,
         artifacts=artifacts,digests={f:digest(folder/f) for f in artifacts}))
    print(msg)
if __name__=="__main__":verify(sys.argv[1])
