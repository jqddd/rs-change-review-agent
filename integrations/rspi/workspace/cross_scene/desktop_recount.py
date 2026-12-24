"""Reproduce and compare the latest published main terminal result without executing a model."""
from pathlib import Path
import hashlib,json,sys,re
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import recount

def quick():
    import verify_quick,provider_math as p
    from collections import defaultdict
    folder=D/"deepseek/sample100"
    values=verify_quick.verify(folder)
    tally=defaultdict(dict)
    for record in p.cm.read(folder,"counts.csv"):
        k=record["id"]
        m=tuple(int(record[q]) for q in ("tp","fp","fn","tn"))
        tally[k][record["method"]]=m
    grid={k:dict(masks=v,pos=v["deepseek"][0]+v["deepseek"][2],side=int(sum(v["deepseek"])**.5),
                 domain="sample") for k,v in tally.items()}
    summary=p.read(folder/"results.json")
    peak=summary["main"]["checks"][0]
    results=p.pair_counts(grid,"deepseek",peak["best"])
    print(f'五类宏 F1 差值 {100*peak["gap"]:+.2f} 个百分点。预知正确任务的查表为 {peak["table"]:.2%}。')
    print(f'只看实际发生变化的单图，DeepSeek {results["win"]} 胜、{results["tie"]} 平、{results["loss"]} 负。另有 {results["empty"]} 对空标签。')
    print("以下为两组共同交图时的合并像素 F1，分母不同。")
    for method,title in (("agent","本机 Qwen 改进版"),("original","本机 Qwen 原调度"),("rules","规则型 Agent")):
        match=values[method]
        keys=[k for k,v in tally.items() if method in v]
        best=max(p.cm.f1(p.cm.plus(tally[k][name] for k in keys))for name in p.cm.BASE)
        print(f'共同 {match["n"]} 对，DeepSeek {match["agent"]:.2%}，{title} {match["other"]:.2%}，最强尺寸固定 {best:.2%}。')
    if (D/"deepseek/dsfresh/results.json").exists():
        x=p.prefix()
        print(f'与 966 条完整对照核对，前 100 条交付和 {x["entries"]:,} 组整数计数一致。')
def run():
    source=D/"release/mixed.json"
    if not source.is_file():
        print("当前还没有完整归档的主比较，复算无需重新启动模型。")
        return
    doc=json.loads(source.read_text())
    b=doc["batch"]
    recount.require(re.fullmatch("[a-f0-9]{16}",b),"bad batch")
    q=D/"panels"/b/"report"
    publication=json.loads((q/"publication.json").read_text())
    report=Path(doc["report"]).resolve(strict=True)
    recount.require(report==D.parent/"workbench/project/outputs"/doc["task"]/"report.md","report location")
    recount.require(hashlib.sha256(report.read_bytes()).hexdigest()==doc["reportHash"],"report hash mismatch")
    audit=report.parent/"agent/audit.json"
    recount.require(hashlib.sha256(audit.read_bytes()).hexdigest()==publication["digests"]["audit.json"],"published summary changed")
    truth=json.loads(audit.read_text())
    result=recount.audit(D/"metrics/monitoring"/b,5000)
    main=result["checks"][0];interval=result["bootstrap"]["versus_reselected"]
    recount.require(truth["n"]==result["n"] and abs(main["gap"]-truth["gap"])<1e-12,"published comparison changed")
    for metric in ("low","high","included"):
        recount.require(abs(interval[metric]-truth["bootstrap"]["versus_reselected"][metric])<1e-12,"uncertainty interval mismatch")
    print(f'已核对工作台批次 {b}。共 {result["n"]}/593 对共同评分样本。')
    print(f'五类宏 F1   Agent {main["agent"]:.2%}   最强尺寸固定 {main["value"]:.2%}   差值 {main["gap"]*100:+.2f} 个百分点。')
    print(f'5,000 次重抽区间 [{interval["low"]*100:+.2f}, {interval["high"]*100:+.2f}] 个百分点。')
    print(f'给定正确任务的较强固定表 {main["known"]:.2%}。')
    if "bound" in result:print(f'全部缺失像素计错时的差值 {result["bound"]["gap"]*100:+.2f} 个百分点。')
    print("首轮报告",report)
    if all((D/"confirmation"/phase/"results.json").is_file() for phase in ("fresh","development")):
        from verify_followup import check_both
        check_both(D,5000)
        if all((D/"paired"/(k+"-results.json")).is_file() for k in ("joined","factors")):
            from verify_paired import read_all
            read_all(D,5000)
        for phase,caption in (("fresh","独立复验"),("development","九类初次分批对照")):
            r=json.loads((D/"confirmation"/phase/"results.json").read_text())
            delivery=r["delivery"]
            counts="，".join(f'{desc} {delivery[k]["overall"]["correct_delivery"]["n"]}/{r["contacts"]}'
                         for k,desc in (("agent","参考调度"),("original","原调度"),("rules","规则型 Agent")))
            print(caption+"按目标交付。"+counts)
        if (D/"deepseek/comparisons.json").exists():
            import extra_recount
            refs=extra_recount.run(D,5000)
            for key,label in (("five","五类复验"),("nine","九类同序回测")):
                r=refs[key]["arms"]
                print(label+"按目标交付。"+"，".join(f'{a} {v["correct_delivery"]}/{v["n"]}'for a,v in r.items()))
        all_reports=D/"metrics/report"
        if (all_reports/"published.json").exists():
            final=json.loads((all_reports/"published.json").read_text())
            path=Path(final["report"]).resolve(strict=True)
            recount.require(path==D.parent/"workbench/project/outputs"/final["task"]/"report.md","summary location")
            recount.require(hashlib.sha256(path.read_bytes()).hexdigest()==final["reportHash"],"published overview has changed")
            book=json.loads((path.parent/"agent/audit.json").read_text())
            for phase in ("fresh","development"):
                recount.require(book["followup"][phase]["result"]==json.loads((D/"confirmation"/phase/"results.json").read_text()),"different final results")
            print("综合报告",path)
if __name__=="__main__":
    if sys.argv[1:]==["--sample100"]:quick()
    else:run()
