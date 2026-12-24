"""Shuffle non-synthetic public requests for the desktop end-to-end exercise."""
from catalog import *
from mcp_services.cross_scene.pipeline import validate
from collections import Counter
from native_cases import archive
from seal_tasks import GOALS

ALT={2:GOALS[2][3],3:GOALS[3][2],4:GOALS[4][3],5:GOALS[5][1],6:GOALS[6][2],
    7:"农田这处采样点要开始在线跟踪。先用前一批数据初始化监测，再用下一批观测更新这个状态。",
    8:GOALS[8][1],9:"请比较两期的近红外和短波红外，分割山火影响范围，按 dNBR 输出。",
    10:GOALS[10][1],11:"地震前后对照，标出受损房屋，同时输出每栋建筑的损毁等级图。",
    12:"我只需要两景雷达的散射变化，不做灾种分类。请给出范围。",
    13:"能用前一景 SAR 和后一景光学数据找变化吗？两种传感器完全不同。",
    14:GOALS[14][2],15:"用高光谱的共同可用通道做变化向量分析，给出强度和变化区域。",
    16:"请把这个点过去的观测按变化时刻分段，并列出历史断点。",
    17:"用两次激光扫描计算后期每个点到前期最近点的距离，标出超过门槛的点。",
    18:"没有指定地物类别或查询点，请在全图自动找出可能的变化目标，分别给出掩膜。"}
def main(tag):
    assert re.fullmatch(r"[a-z][a-z0-9_]{2,25}",tag)
    dest=D/"protocol"/tag
    assert not dest.exists()
    src=D/"protocol/freshmix"
    q=load(src/"requests.json");a=load(src/"answers.json")
    entries={};truth={}
    def put(req,expected):
        n=len(entries)
        k="P"+hashlib.sha256(("requests-rspi-v1/"+tag+"-"+str(n)).encode()).hexdigest()[:9]
        assert k not in entries
        validate(req);assert expected["kind"]!="synthetic"
        entries[k]=req;truth[k]=expected
    def replace(n,p,kind,source,idx=0):
        key=next(k for k,t in a.items() if t["group"]=="primary" and t["task"]==f"T{n:02d}")
        req=q[key].copy();answer=a[key].copy()
        item=pick(p,idx)
        inputs={k:v for k,v in item["paths"].items() if k!="target"}
        req.update(inputs=inputs,pins=all_files(inputs))
        answer.update(kind=kind,source=source,unit=item["key"])
        if "target" in item["paths"]:answer.update(target=item["paths"]["target"],target_sha256=item["hashes"]["target"])
        return req,answer
    for key,r in q.items():
        expected=a[key]
        n=0 if expected["task"]=="unknown" else int(expected["task"][1:])
        group=expected["group"]
        if group=="transfer" or group=="extension" and n==6:continue
        if group=="primary" and n==10:r,expected=replace(10,"slides_labelled","real_labelled","Sentinel-2 与 GBMT-SLID")
        if n==15:expected.update(source="AVIRIS Classic L2")
        if group=="guard" and n==17:
            raw,_=replace(17,"cloud","real_unlabelled","Schneeferner")
            r=dict(r,inputs=raw["inputs"],pins=raw["pins"])
            expected.update(source="Schneeferner 点云",kind="real_unlabelled")
        if group=="guard" and n==18:
            m=load(pick("open_point")["paths"]["manifest"])
            m["point"]["x"]=256 # 256 pixels wide, zero-based, deliberately out of bounds
            sample=archive("open_no","outside",m)
            r=dict(r,inputs=sample["paths"],pins=all_files(sample["paths"]))
            expected.update(source="Maxar 窗口外查询点",kind="real_unlabelled")
        put(r,expected)
        if group=="primary" and n in ALT:
            substitutions={2:("road-256-test-25","RB-SCD",9),3:("sysu-256-test-48","SYSU-CD",11),
               4:("second-512-test-20","SECOND",7),5:("forest-256-test-332","JL1-CD-Trees",132),
               6:("clcd-512-test-120","CLCD",27),8:("flood","Kuro Siwo GRD",40),
               10:("emilia","GBMT-SLID",2),14:("urban","OSCD",67)}
            if n in substitutions:
                obj,label,ix=substitutions[n]
                other,meta=replace(n,obj,"real_labelled",label,ix)
            else:other,meta=r.copy(),expected.copy()
            put(dict(other,question=ALT[n],group="transfer"),dict(meta,group="transfer"))
    assert sum(v["group"]=="primary" for v in entries.values())==18
    save(dest/"requests.json",entries);save(dest/"answers.json",truth)
    order=sorted(entries)
    save(dest/"sealed.json",dict(plan=sha(D/"PROTOCOL.md"),mixed=sha(D/"protocol/MIXED.md"),requests=sha(dest/"requests.json"),answers=sha(dest/"answers.json"),count=len(entries)))
    print(len(entries),Counter(v["group"] for v in entries.values()))
    print("primary in actual order",[truth[k]["task"] for k in order if truth[k]["group"]=="primary"])
if __name__=="__main__":main(sys.argv[1])
