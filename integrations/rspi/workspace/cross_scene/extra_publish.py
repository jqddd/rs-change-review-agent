"""Supplement reserved for the multilingual, multisensor and generic-request checks."""
from monitor_publish import *
from seal_generic import Q
from seal_tasks import SETS

class_names={"urban":"多光谱城市","burn":"单景火烧迹地","slide":"滑坡","flood":"雷达洪水"}
def add_counts(arrs):
    a=np.array(arrs or [[0,0,0,0]],np.int64).sum(axis=0)
    return metric(a)
def retain(row):
    return {n:row[n] for n in FIELDS}
def masked(a,y):
    check(a.shape==y.shape,"grid mismatch")
    if not ((a!=255)&(y!=255)).any():return None
    return conf(a,y)
def supplemental(batch,linked=""):
    ar=Archive(batch).verify()
    check(ar.mode==("rules" if ar.name=="georule" else "local") and not ar.fixed,"unexpected verification role")
    answers=ar.answers();evidence=ar.evidence()
    dest=ar.base/"report";dest.mkdir(exist_ok=True)
    plan,info,cost=counters(ar,answers)
    csvout(dest/"selection.csv",plan)
    csvout(dest/"timings.csv",[timed(k,v,"supplement") for k,v in sorted(cost.items())])
    save(dest/"evidence.json",evidence)
    if ar.name in ("geoall","georule"):
        label="固定关键词" if ar.name=="georule" else "本机 Agent"
        check(not linked and dict(Counter(x["domain"] for x in answers.values()))==dict(urban=297,slide=4,flood=73,burn=120),"sensor mix")
        facts=sensors(ar,plan,answers)
        rows=facts['groups']
        n=info["total"]
        msg=f'{label} 对四类多传感器任务混排 {n} 次。按目标交付 {info["correct_delivery"]} 次，实际评分 {sum(x["scored"] for x in rows)} 次。'
        points=[f'{x["name"]}有 {x["scored"]}/{x["n"]} 次获得同网格的可评估结果，有效像素上的变化 F1 为 {pct(x["f1"])}。' for x in rows]
        methods=["逐条通过工作台接收中文目标和允许的输入字段。只在任务与输出匹配、有共同有效像素的样本上累积混淆计数。保留空前景样本的误报。",
           f'共 {info["changes"]} 次任务切换，{info["one"]} 次经检查只剩一种工具，{info["multi"]} 次有多个工具。']
        limits=["不同任务有各自的观测通道与标签，不能据此给出统一准确率，也不能用来扩大主实验的样本量。",
           "城市窗口来自十个城市。洪水使用公开测试分片中满足观测条件的 73 组。滑坡只有一个事件的四个窗口。",
           "火烧采用作者测试划分。120 个样本编号均与训练集不同，55 个来自训练出现过的瓦片，65 个来自训练清单中未出现的瓦片。"]
        split=facts["hls_split"]
        points.append(f'火烧样本按训练瓦片拆开，区域编号未在训练清单中出现的组 F1 为 {pct(split["different_tiles"]["f1"])}，编号重叠的组为 {pct(split["shared_tiles"]["f1"])}。')
        labels=["任务","请求","按目标交付","自动完成","可评分","有效像素","精确率","召回率","F1","IoU"]
        report=[[r['name'],r['n'],r["delivered"],r['automatic'],r["scored"],f"{r['scored_pixels']:,}",*[pct(r[k]) for k in ("precision","recall","f1","iou")]] for r in rows]
        title="多传感器变化监测 · "+label
    elif ar.name=="generic":
        check(linked and len(plan)==593 and all(x["question"]==Q for x in plan),"wrong question")
        facts=generic(ar,plan,answers,linked)
        rows=facts["groups"];v=facts["common"]
        msg=f'同一条通用需求覆盖 {len(plan)} 对图，产出同网格二值图 {facts["binary"]} 次。'
        points=[f'原有具体需求与通用需求有 {v["n"]} 个共同输出。与各自原任务标签的宏 F1 分别为 {pct(v["specific"])} 和 {pct(v["generic"])}。',
                f'同一问题下，{info["one"]} 条仅剩一个候选，{info["multi"]} 条需要继续在多个候选中选择。',
                '通用问题的实际工具分布为'+"、".join(f'{NAMES.get(t,t)} {n}' for t,n in info["model_choices"].items())+"。"]
        methods=[f"同一问题为“{Q}”","与主实验保持图像、模拟请求次序、本地模型、工具及阈值相同。逐条重新调用工作台并核验输出。"]
        limits=["只有综合地物标签直接对应这条通用需求。其余列仅量化隐藏具体目标后与原标签的重合程度，不代表对任意变化的检测精度。",
           "不根据该结果替换主要对照。每一列只在同时有输出的样本上作同条件比较，并另报缺失数。"]
        labels=["来源","图对","通用输出","共同输出","具体问题 F1","通用问题与原标签重合度","同模型次数"]
        report=[[r["source"],r["n"],r["binary"],r["common"],pct(r["specific"]),pct(r["generic"]),r["same_tool"]] for r in rows]
        title="同一通用需求对照"
    else:raise ValueError("unexpected job")
    audit=dict(evidence=evidence,decisions=info,details=facts,linked=linked or None,script=sha(Path(__file__)))
    save(dest/"audit.json",audit)
    csvout(dest/"summary.csv",rows)
    table_rows=["|"+"|".join(labels)+"|","|"+"|".join(["---"]+["---:"]*(len(labels)-1))+"|"]
    table_rows+=["|"+"|".join(str(v) for v in r)+"|" for r in report]
    detail="\n\n".join(["# "+title,msg,*points,"\n".join(table_rows),"## 方法",*methods,"## 限制",*limits,"批次 "+batch])+"\n"
    save_publication(dest,batch,msg,points,methods,limits,
       ["summary.csv","evidence.json","audit.json","quality.csv","selection.csv","timings.csv"],detail,
       f"工作台调用和文件证据已逐项核对，批次 {batch}。","遥感 Agent · "+title)
    print(msg,flush=True)
def sensors(ar,plan,q):
    out=[];groups=[]
    for r in plan:
        k=r["id"];a=q[k];u=a["domain"]
        y=readmask(pinned(Path(a["target"]),a["target_sha256"]))
        check(y.ndim==2 and np.isin(y,[0,1,255]).all(),"bad reference")
        row=ar.rows[k]
        p=mask_for(row) if r["correct_delivery"] else None
        c=None
        if p is not None:
            check(p.shape==y.shape,"unaligned result")
            _,art=live(row)
            v=readmask(art["valid_mask"])
            check(np.array_equal(p!=255,v==1),"invalid pixels mismatch")
            if u=="flood":
                z=readmask(art["water_classes"])
                check(np.array_equal(np.where(v==1,z==2,255),p),"wrong flood definition")
            c=masked(p,y)
        out.append(dict(id=k,domain=u,task=a["task"],source=a["source"],parent=a["parent"],
               delivered=r["correct_delivery"],automatic=r["automatic"],scored=c is not None,
               labelled_pixels=int((y!=255).sum()),scored_pixels=sum(c[n] for n in FIELDS) if c else 0,
               available_positive=int((y==1).sum()),**(retain(c) if c else dict.fromkeys(FIELDS,None))))
    for key in class_names:
        a=[r for r in out if r["domain"]==key]
        scored=[r for r in a if r["scored"]]
        groups.append(dict(domain=key,name=class_names[key],source=a[0]["source"],task=a[0]["task"],n=len(a),
             delivered=sum(r["delivered"] for r in a),automatic=sum(r["automatic"] for r in a),scored=len(scored),
             labelled_pixels=sum(r["labelled_pixels"] for r in a),scored_pixels=sum(r["scored_pixels"] for r in a),
             positive_samples=sum(r["tp"]+r["fn"]>0 for r in scored),
             **add_counts([[r[n] for n in FIELDS] for r in scored])))
    areas=set(load(D/"protocol/hls-sampling.json")["tile_ids_also_in_training"])
    subsets={}
    for group,shared in (("different_tiles",False),("shared_tiles",True)):
        subset=[r for r in out if r["domain"]=="burn" and (r["parent"] in areas)==shared]
        scored=[r for r in subset if r["scored"]]
        for r in subset:r["training_area"]=group
        subsets[group]=dict(n=len(subset),tiles=len({r["parent"] for r in subset}),scored=len(scored),
                          **add_counts([[r[n] for n in FIELDS] for r in scored]))
    for r in out:r.setdefault("training_area","")
    csvout(ar.base/"report/quality.csv",out)
    return dict(groups=groups,hls_split=subsets,sampling={k:sha(D/f"protocol/{k}-sampling.json") for k in ("urban","flood","hls")})
def generic(ar,plan,q,linked):
    livejob=Archive(linked,ar.approved).verify()
    check(livejob.name=="mixedlocal" and livejob.order==ar.order and livejob.answers()==q,"changed main support")
    out=[];groups=[];traces=[]
    for k in ar.order:
        a=q[k];u=a["domain"]
        x={field:v for field,v in livejob.catalog[k].items() if field!="question"}
        check(dict(x,question=Q)==ar.catalog[k],"changed inputs")
        y=readmask(pinned(Path(a["target"]),a["target_sha256"]))
        main=livejob.rows[k];new=ar.rows[k]
        spec=mask_for(main);gen=mask_for(new)
        tool=live(new)[0];old=live(main)[0]
        has=gen is not None and gen.shape==y.shape
        paired_ok=has and spec is not None and spec.shape==y.shape
        match=bool(tool and tool==old)
        if match and paired_ok:check(np.array_equal(gen,spec),"nonrepeatable selected model")
        if paired_ok:
            pair=[counts_vec(t,y) for t in [spec,gen]]
            check(all(sum(z)==y.size for z in pair),"different pixel support")
            traces.append(dict(id=k,parent=a["parent"],domain=u,counts=np.stack(pair)))
        items={prefix+"_"+n:(int(pair[j][i]) if paired_ok else None)
             for j,prefix in enumerate(("specific","generic")) for i,n in enumerate(FIELDS)}
        out.append(dict(id=k,domain=u,parent=a["parent"],old=old,selected=tool,binary=has,common=paired_ok,same=match,**items))
    for u in MAIN:
        source=[r for r in out if r["domain"]==u]
        pairs=[r["counts"] for r in traces if r["domain"]==u]
        val=[metric(v)["f1"] for v in np.stack(pairs).sum(axis=0)] if pairs else [None,None]
        groups.append(dict(domain=u,source=SETS[u][2],n=len(source),binary=sum(r["binary"] for r in source),common=len(pairs),
                  specific=val[0],generic=val[1],same_tool=sum(r["same"] for r in source)))
    result=paired_support_summary(traces)
    csvout(ar.base/"report/quality.csv",out)
    return dict(groups=groups,main=linked,common=dict(n=len(traces),specific=result.get("agent"),generic=result.get("rule")),
            repeated=sum(r["same"] for r in out),binary=sum(r["binary"] for r in out))
if __name__=="__main__":supplemental(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else "")
