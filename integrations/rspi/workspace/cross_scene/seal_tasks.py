"""Reproducible mixed workloads. Truth appears only in a distinct, hash-bound evaluation file."""
from setup_tools import *
from catalog import all_files,QUESTION
from mcp_services.cross_scene.tasks import COMPETITORS,mixed_key,check,validate,safe_name
from collections import Counter
from PIL import Image
import re
# Canonical prompt plus ordinary phrasings. Same prompts for both general-land-cover datasets.
GOALS={
    2:[QUESTION[2],"两期之间哪些公路路段有改动？用掩膜标明。","想核查路面和交通路网，帮我圈出与上次不同的位置。","比较前后两次拍摄，给我道路变化范围。","这两期图里，路是在哪里改建或消失的？只要路段变化区域。","只看道路网络。请返回路网变化的二值图。"],
    3:[QUESTION[3],"请提取两期所有地物的变化，不区分类别。","我只想看前后变化的总范围，不用区分各类地物，给张变化掩膜。","无论是房屋、树木还是道路有改变都算，统一到一张变化二值图。","这两期影像里混合地物有哪些地方不同？全都画出来。","把所有地表目标的变化合并成一个前景，不用地类标签。"],
    4:[QUESTION[4],"能否把变化前后的地类分别画出来，并给出转换关系？","我需要逐像素的语义变化分析，要知道从哪一类变成哪一类。","除了哪里变了，我还要两期地类和它们的转移图。","请返回发生转换的地方及前后两个时期对应的地表类别。","对比两期土地利用类型，给出两期分类和转换结果。"],
    5:[QUESTION[5],"只关心树林，比较两张图中的林木覆盖变化。","请标出树冠覆盖和成片森林的变化范围。","两期比较，哪些地方的森林发生变化？","把林地覆盖发生变化的位置做成一张二值掩膜。","这片区域主要看树木覆盖，圈出两次拍摄之间的改变。"],
    6:[QUESTION[6],"请标出前后两次的农田范围有哪些改变。","哪些农业田块发生变化？只圈出这类区域。","我想找出耕地面积发生转换的位置，请输出范围图。","请核查这两景中的耕地变化，不需要判断转入还是转出。","帮我把农田覆盖改变的部分标到图上。"],
    8:[QUESTION[8],"请把雷达影像里的长期水体和本次淹没范围分开。","结合灾前两期观测，标出灾后洪水候选区和常年河湖。"],
    9:["请用这景灾后影像提取火烧迹地，输出像素掩膜。","单期火烧痕迹检测，帮忙标出受火影响的区域。","根据这一景卫星数据分割烧毁区。"],
    10:[QUESTION[10],"现有灾前和灾后两期光学观测与高程数据，标明新发生的滑坡。"],
    14:[QUESTION[14],"比较这两期多光谱影像的指定城区窗口，标出城市变化位置。","利用完整的十三个波段识别指定城市区域的变化。"]
}
SETS={
    "road":(2,"road-256-test-25","RB-SCD"),
    "land512":(3,"dsifn-512-test-48","DSIFN-CD"),
    "land256":(3,"sysu-256-test-48","SYSU-CD"),
    "semantic":(4,"second-512-test-20","SECOND"),
    "forest":(5,"forest-256-test-332","JL1-CD-Trees"),
    "scaled":(5,"forest_scaled","JL1-CD-Trees 整图缩放"),
    "crop":(6,"clcd-512-test-120","CLCD"),
    "flood":(8,"flood","Kuro Siwo"),
    "burn":(9,"hls","HLS BurnScars"),
    "slide":(10,"emilia","GBMT-SLID"),
    "urban":(14,"urban","OSCD")}
MAIN=("road","land512","land256","semantic","forest","crop")
def save_new(p,obj):
    if p.exists():check(load(p)==obj,"sealed file exists "+p.name)
    else:save(p,obj)

def seal(name,mode,groups,small=False):
    safe_name(name)
    assert mode in ("local","rules")
    root=D/"protocol"
    inputs={};keys={};seen=set()
    for slug in groups:
        n,src,label=SETS[slug]
        allrows=load(root/(src+".json"))
        rows=allrows[:1] if small else allrows
        for i,row in enumerate(rows):
            q=GOALS[n][i%len(GOALS[n])]
            k=row["id"];assert k not in keys
            fields={role:path for role,path in row['paths'].items() if role in ("before","after","manifest")}
            pins=all_files(fields)
            assert all(pins[p]==row["hashes"][key] for key,p in fields.items())
            controls=[]
            if "before" in fields:
                assert set(fields)=={"before","after"}
                with Image.open(fields["before"]) as a,Image.open(fields["after"]) as b:
                    assert a.size==b.size==(row["size"],row["size"]) and a.mode==b.mode=="RGB"
                    ident=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()
                    if ident in seen:print("repeated RGB pair",k)
                    seen.add(ident)
                controls=list(COMPETITORS[row["size"]])
            inputs[k]=dict(pins=pins,inputs=fields,question=q,controls=controls)
            validate(inputs[k])
            gt=row["paths"]["target"];assert gt not in pins and sha(gt)==row["hashes"]["target"]
            keys[k]=dict(domain=slug,source=label,task=f"T{n:02d}",sample=row["key"],parent=str(row.get("parent",str(row["key"]).split("#")[0])),
                 size=row.get("size"),target=gt,target_sha256=sha(gt))
            if n==4:
                files={role:str(D/"data/second"/folder/row["key"]) for role,folder in (("semantic_before","GT_T1"),("semantic_after","GT_T2"))}
                keys[k]["semantic"]={a:dict(path=p,sha256=sha(p)) for a,p in files.items()}
    order=sorted(inputs,key=mixed_key)
    changes=sum(keys[k]["task"]!=keys[j]["task"] for k,j in zip(order,order[1:]))
    if tuple(groups)==MAIN and not small:check(len(order)==593 and changes>220,"wrong mix")
    entry=root/(name+".entries.json");truth=root/(name+".answers.json")
    save_new(entry,inputs);save_new(truth,keys)
    code=[Path(__file__),D/"protocol/MIXED.md",D/"protocol/COSTS.md",D/"local_model.py",D/"discovery/audit.json",D/"setup_tools.py",
        *(S/"agent_framework"/(k+".py") for k in ("mcp_bridge","adaptive","tool_selection","vision_scene")),
        *(S/"mcp_services/cross_scene"/(k+".py") for k in ("live_bridge","pipeline","tasks","router","selector"))]
    cfg=dict(type="panel",count=len(order),mode=mode,order=order,entries=sha(entry),evidence_key=sha(truth),
       fixed=mode=="rules",reset_after=1024,code={str(p):sha(p) for p in code})
    p=root/(name+".job.json")
    save_new(p,cfg)
    print(name,mode,len(order),changes,Counter(v["domain"] for v in keys.values()),sha(p))
    return sha(p)
if __name__=="__main__":
    name,mode,kind=sys.argv[1:4]
    groups={"mixed":MAIN,"more":("urban","slide","flood"),"burn":("burn",),"forest":("scaled",),
            "check":("road","land512","semantic","forest","crop","slide")}[kind]
    seal(name,mode,groups,kind=="check" or "sample" in sys.argv[4:])
