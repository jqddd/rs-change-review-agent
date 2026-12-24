"""The 1,024-window point was one of the pre-scoring frozen budget choices."""
from evidence import *
from describe import pct,table,interval
from score import write_table

def publish_half(batch,folder,results,timing,evidence):
    high=evidence["bootstrap"]
    d=evidence["point_comparison"]
    half=evidence["measured"]
    m=results["metrics"]
    full=m["all"]
    check(half["reviews"]==1024 and full["reviews"]==2042 and high["saved_vs_all"]==d["saved"],"wrong comparison")
    rows=[("TinyCD 直出",m["base"]),("整批复核 256 片",m["pool_uncertain_2"]),
          ("整批复核 1,024 片",half),("全量复核",full)]
    write_table(folder/"summary.csv",[dict(策略=k,复核次数=v["reviews"],TP=v["TP"],FP=v["FP"],
                FN=v["FN"],错误合计=v["errors"],F1=v["f1"],IoU=v["iou"]) for k,v in rows])
    calls=full["reviews"]-half["reviews"]
    msg=f"少调用 {calls:,} 次复核模型，多错 {-d['saved']:,} 个像素。与全量复核相比，F1 变化 {d['f1pp']:+.5f} 个百分点。"
    check(d["saved"]==full["errors"]-half["errors"] and calls>0,"wrong half budget")
    description=(msg+"\n\n"+table(rows)+
       f"\n\n在 2,042 个有效窗口上，第二模型调用量减少 {100*calls/2042:.2f}%，两个检测器合计调用量减少 {100*calls/4084:.2f}%。"
       "这些是实际次数，不能直接当成耗时、功耗或货币成本降幅。")
    items=[
       dict(text=f"全量有 4,084 次检测器调用，限额有 3,066 次。其中 TinyCD 各 2,042 次。",
            status="observed",assets=["audit.json","timings.csv"]),
       dict(text=f"相对全量复核，误报变化 {d['delta_fp']:+,}，漏检变化 {d['delta_fn']:+,} 个像素。",
            status="observed",assets=["summary.csv"]),
       dict(text=f"以 3 公里地理组重抽，F1 差值 95% 区间为 {interval(high['geo3km']['f1pp_ci'],'.5f')} 个百分点。",
            status="inferred",assets=["evidence.json"])]
    methods=[
        "工作台对 128 对公开双期图重新执行输入网格、质量检查与 TinyCD。6 个窗口因纹理不足排除。两组使用相同有效范围。",
        "按初检概率处于 [0.4, 0.6] 的像素数分配整批名额，选片锁定后才运行 SNUNet-C16。复核窗口取两模型概率均值并执行原工作台的复核与统计。",
        "全量参考来自工作台的全候选实测。1,024 个窗口的决策在计分前冻结，查看预算曲线后另做限额实跑。3 公里地理组按图中心连通，5,000 次配对重抽并重排预算。"]
    limits=["仅反映同域工作台复验。点估计很接近，未预设等效或非劣界值，不能据此声称两组等效。",
            "需等待所有初检。未独立验证配准，仅报告原网格估计。未调用语言模型。"]
    payload=dict(title=f"Scene C 半量与全量复核 · {batch[-6:]}",summary=description,findings=items,methods=methods,
             verification=f"批次 {batch}。共核对 {timing['mcp_calls']:,} 次工作台底层工具调用，选片、输入与交付掩膜指纹一致。",limitations=limits)
    artifacts=["summary.csv","audit.json","timings.csv","evidence.json","comparison.png"]
    save(folder/"publication.json",dict(batch=batch,count=128,report=payload,message=msg,
         artifacts=artifacts,digests={f:digest(folder/f) for f in artifacts}))
    print(msg)
