"""Report the added complete-order comparison separately from the registered split controls."""
from confirm_reader import *
from confirm_notes import table
PAIRED=D/"paired"
ARM={"base":"原调度","guide":"仅产物说明","memory":"仅历史成绩","both":"两项都加"}
EFFECT={"both_vs_base":"两项都加 − 原调度","memory_without_guide":"仅加历史 − 原调度",
        "memory_given_guide":"两项都加 − 仅加说明","guide_without_memory":"仅加说明 − 原调度",
        "guide_given_memory":"两项都加 − 仅加历史","interaction":"两项改动的交互项"}
def load_matched():
    data={}
    for kind in ("factors","joined"):
        data[kind]=dict(result=readjson(PAIRED/(kind+"-results.json")),evidence=readjson(PAIRED/(kind+"-evidence.json")))
    return data
def joint_title(obj):
    x=obj["joined"]["result"];hits=x["delivery"]
    a,b,c=[hits[k]["correct_delivery"] for k in ("agent","original","rules")]
    return (f'同一顺序混排九类共 {x["n"]:,} 条，每组切换目标 {x["changes"]} 次。参考调度按目标交付 {a["n"]} 条，'
       f'原调度 {b["n"]} 条，规则型 Agent {c["n"]} 条。参考调度相对关键词相差 {gap(a["rate"]-c["rate"])}。')
def factor_title(obj):
    x=obj["factors"]["result"];v=x["primary"];counts=x["delivery"]
    s="四组实测按目标交付数依次为"+"、".join(n+" "+str(counts[k]["correct_delivery"]["n"]) for k,n in ARM.items())+"。"
    if "undefined" in v:return s+"共同输出未覆盖所有任务，不能估计完整精度差。"
    return s+(f'在共同可评的 {v["n"]} 对图上，已有产物说明时再加历史成绩，宏 F1 相差 {gap(v["delta"]["memory_given_guide"])}。')
def present(obj):
    x=obj["factors"]["result"];main=x["primary"];joint=obj["joined"]["result"]
    components=[]
    for k,label_ in ARM.items():
        v=x["delivery"][k]
        components.append(dict(name=label_,delivered=v["correct_delivery"]["n"],auto=v["automatic"]["n"],masks=v["binary_available"]["n"],
          history=v["history"],f1=main.get("macro",{}).get(k),bound=x["bound"].get("macro",{}).get(k)))
    effects=[]
    for tag,title in EFFECT.items():
        ci=x.get("bootstrap",{}).get("effects",{}).get(tag,{})
        effects.append(dict(title=title,n=x["net_delivery"][tag],d=main.get("delta",{}).get(tag),ci=interval(ci),count=ci.get("included",0)))
    full=[]
    for k,label_ in ROLES.items():
        v=joint["delivery"][k];a=v["correct_delivery"]
        full.append(dict(name=label_,delivered=a["n"],raw=a["rate"],bytask=a["by_task"],byq=a["by_question"],
          auto=v["automatic"]["n"],masks=v["binary_available"]["n"]))
    return dict(caption=joint_title(obj),description=factor_title(obj),n=main["n"],groups=components,
          effects=effects,full=full,repeat=change_info(obj))
def change_info(obj):
    r=obj["joined"]["result"];e=obj["joined"]["evidence"]
    drift=r["previous_mismatches"]
    n=sum(len({i for ids in drift[key].values()for i in ids})for key in ("original","rules"))
    titles="原调度和关键词与最初两批分开运行的记录相比"
    if n:
        detail=titles+f'，在识别、候选、选择、交付或状态上有 {n} 条流程记录不同。两套数字都保留，同序对照采用新运行结果。'
    else:detail=titles+"，逐条核对的任务、候选、选择、状态和交付标记均一致。"
    return detail+f'同工具交付的掩膜有 {sum(e["equal"].values()):,} 张逐像素相同，{len(e["different"])} 张不同。'
def notes(obj):
    p=present(obj)
    f=obj["factors"]["result"];joined=obj["joined"]["result"]
    labels=[["原版","无","无","nextbase"],["仅产物说明","有","无","guideonly"],["仅历史成绩","无","有","memoryonly"],["两项都加","有","有","nextagent"]]
    ftable=table(["完整运行","交付 / 966","自动完成","有掩膜","历史调用","四组共同宏 F1","全部缺失像素计错"],
         [[u["name"],u["delivered"],u["auto"],u["masks"],u["history"],pc(u["f1"]),pc(u["bound"])]for u in p["groups"]])
    etable=table(["同条件差值","交付净变化","宏 F1 差（百分点）","95% 区间（百分点）","有效重抽"],
         [[u["title"],u["n"],diff(u["d"]),u["ci"],u["count"]]for u in p["effects"]])
    jtable=table(["全流程独立执行","交付 / 1087","按请求","九类等权","问法等权","自动完成","有掩膜"],
        [[u["name"],u["delivered"],pc(u["raw"]),pc(u["bytask"]),pc(u["byq"]),u["auto"],u["masks"]]for u in p["full"]])
    jt=table(["监测目标","请求数","参考调度交付","原版交付","关键词交付"],
             [[name,joined["delivery"]["agent"]["correct_delivery"]["tasks"][t]["denom"],
             *[joined["delivery"][role]["correct_delivery"]["tasks"][t]["n"]for role in ROLES]] for t,name in TASKS.items()])
    diffs=table(["比较对象","仅参考交付","仅对照交付","两者都交付","两者都未交付","按问法胜 / 平 / 负"],
        [[ROLES[key],q["gain"],q["loss"],q["both"],q["neither"],f'{q["win_questions"]} / {q["tied_questions"]} / {q["loss_questions"]}'] for key,q in joined["matched"].items()])
    n=f["matching"]["counterfactual"]
    def value(name):return n.get(name,0)
    runs={k:v for p2 in obj.values() for k,v in p2["evidence"]["web"].items()}
    evidence=table(["实际执行","工作台任务号","批次"],
        [[name,r["task"],r["batch"]]for name,r in runs.items()])
    main=["## 四组完整运行能解释什么",
      "在独立样本的初次执行还没结束时，追加了两组单独改动的对照。方案与评分程序在新图的首轮语言模型调度前冻结。附加比较保留原先的主判据，没有用复验成绩选方案。",
      table(["调度","产物说明","可用时提供历史成绩","本机命令参数"],labels),
      p["description"],ftable,
      "四组都经工作台实际执行，规划、预检、检测和交付各自独立。单次只给预定的那项信息。历史成绩仅在预检确有两个指定候选、优先级均衡时出现。共同精度只使用四组都有掩膜的请求。即使任务选错，有同网格掩膜仍计入。没有掩膜的请求保留在交付率及极端下界。",
      etable,
      "交互项为补充说明后历史信息的效果，减去没有补充说明时历史信息的效果。配对区间在七个来源内分层，以母图重抽 5,000 次。多个差值用于解释，不做多重比较校正。交付数变化使用全部 966 条请求，宏 F1 变化使用上文四组共同输出。",
      f'离线替换核查。原版有输出时，保留原候选并在双候选时统一用 BiFA，与仅补充历史的真实运行有 {value("memory_base_equal_counts")}/{value("memory_base_available")} 条整数计数一致。仅加说明后再套用这条规则，与两项都加的真实运行有 {value("both_guide_equal_counts")}/{value("both_guide_available")} 条一致。这个核对比较的是混淆计数。原生输出与独立固定模型之间的逐像素核对另行执行。',
      "## 九类合并后，让三条流程按完全相同的顺序跑",
      p["caption"],jtable,jt,diffs,p["repeat"],
      "本表采用同一顺序下完整重跑的三份实测。它覆盖用户请求到文件交付的链路。原始计划中分批的对照记录在后文单列。输入来自开发集，包含 12 对历史参考图，不能当作新的泛化样本。",
      evidence]
    return main
def insert_memo(text,obj):
    q=present(obj)
    start=text.index("## 九类合并后还能否工作")
    stop=text.index("## 可讨论的边界")
    body=["## 两项改动分别带来什么",q["description"],
          table(["完整执行","交付 / 966","自动完成","四组共同宏 F1"],
            [[u["name"],u["delivered"],u["auto"],pc(u["f1"])]for u in q["groups"]]),
          "四组都经过完整工作台。只加成绩时仍由模型决定。这里的共同精度不包含漏交，交付数涵盖全部请求。",
          "## 三条流程在九类混排下的交付",
          q["caption"],q["repeat"],
          "九类扩展到雷达洪水、火烧迹地、滑坡和多光谱城市变化。这项回测包含历史参考图，只用于解释链路和覆盖。传感器像素成绩分开统计。18 类功能验收另报，建筑单项不计分。"]
    return text[:start]+"\n\n".join(body)+"\n\n"+text[stop:]
def render():
    parts={phase:panel(phase,packaged(phase),questions(phase)) for phase in PHASES}
    payload=dict(tasks=TASKS,methods=ROLES,panels=parts,paired=present(load_matched()))
    dest=D/"独立复验.html"
    write_page(payload,dest)
    print(dest.name,dest.stat().st_size,filehash(dest))
if __name__=="__main__":render()
