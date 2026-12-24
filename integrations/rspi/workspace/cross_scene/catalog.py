"""Prepare a path-restricted task catalog. The benchmark key lives in a separate file."""
from setup_tools import *
from pairs import code
from native_cases import BASE
import re
# The planner never sees these keys or the expected outputs.
QUESTION={
 1:"两张航片中哪些地方的建筑轮廓发生了变化？请画出变化掩膜，统计像素和区域。",
 2:"想检查两次拍摄间道路网络的变化，帮我把有变化的路段标出来。",
 3:"房屋、植被和水边的变化我都关心，给一张不区分类别的二值变化图。",
 4:"想知道每块地原来是什么地类，后来变成了什么。请给出两期分类图和地类转移图。",
 5:"请标出林地树木覆盖发生变化的位置，给我一张森林变化图。",
 6:"请比较两期影像中的耕地范围，把发生耕地转换的位置圈出来。",
 7:"请先用前一段观测为这个农田点建立在线监测状态，再接入后续观测，更新监测结果。",
 8:"这里有两景灾前雷达和一景灾后雷达，请区分常年水体和洪水淹没候选。",
 9:"请用两期近红外和短波红外计算燃烧指数差，帮我找火烧迹地。",
 10:"对照降雨前后的卫星影像，结合坡度等地形，找出新增滑坡的范围。",
 11:"灾后哪些建筑受损了？请提取建筑范围并给出损毁等级。",
 12:"请对这两期同轨合成孔径雷达影像找出后向散射发生变化的区域，不用解释成某种灾害。",
 13:"只有早期雷达和后期光学影像，请找出跨传感器的异构变化。",
 14:"请对比两期多光谱城市影像的全部十三个波段，输出指定城区窗口的变化掩膜。",
 15:"对两期高光谱立方体的共同有效波段计算变化向量幅度，标出发生变化的像素。",
 16:"回看这个地块采样点的整段历史观测，给出时序断点和分段记录。",
 17:"请计算两期点云之间的最近邻距离，找出几何差异超过阈值的点。",
 18:"先不指定目标类别，自动在整幅图中找出值得复核的变化候选，并列出各候选掩膜。"}
special={7:("chain","standard"),9:("detect","dnbr"),15:("detect","cva"),18:("automatic","standard")}
def manifest(path,update=None):
    paths=dict(manifest=str(path))
    if update:paths["update"]=str(update)
    return dict(paths=paths,hashes={k:sha(v) for k,v in paths.items()})
def pick(file,i=0):
    return load(D/"protocol"/(file+".json"))[i]
def all_files(inputs):
    files=set()
    def visit(value,d):
        if isinstance(value,list):
            for v in value:visit(v,d)
        elif isinstance(value,dict):
            for v in value.values():visit(v,d)
        elif isinstance(value,str) and len(value)<512 and "://" not in value and not value.startswith("//"):
            p=(d/value).resolve()
            if p.is_relative_to(D/"answers"):raise ValueError("target in inputs")
            if not (p.is_relative_to(BASE) or p.is_relative_to(D/"pool") or p.is_relative_to(D/"data/geo") or p.is_relative_to(D/"native") or p.is_relative_to(S/"configs") or p.is_relative_to(MAC/"configs")):return
            if p.is_file():files.add(p)
    for k,path in inputs.items():
        p=Path(path).resolve(strict=True);files.add(p)
        if k in ("manifest","update"):visit(load(p),p.parent)
    return {str(p):sha(p) for p in files}
def freeze(tag):
    assert re.fullmatch(r"[a-z][a-z0-9_]{1,28}",tag)
    dest=D/"protocol"/tag
    if (dest/"sealed.json").exists():raise ValueError("sealed")
    samples={};answers={}
    def add(n,row,source,kind,*,goal=None,role="primary",expected=None,operation=None,requirement=None):
        key="P"+hashlib.sha256((tag+"/"+str(len(samples))).encode()).hexdigest()[:9]
        op,req=special.get(n,("detect","standard"))
        fields={k:v for k,v in row["paths"].items() if k in ("manifest","update","before","after")}
        pins=all_files(fields)
        for k,path in fields.items():assert pins[path]==row["hashes"][k]
        question=goal or QUESTION[n]
        samples[key]=dict(question=question,inputs=fields,pins=pins,group=role,
                          allow_paired_estimate=bool("before" in fields and kind=="real_labelled"))
        a=dict(task=f"T{n:02d}" if n else "unknown",operation=operation or op,requirement=requirement or req,
            accepted=expected or ["completed","needs_review"],source=source,kind=kind,group=role,unit=row.get("key"))
        if "target" in row["paths"]:
            a.update(target=row["paths"]["target"],target_sha256=row["hashes"]["target"])
        answers[key]=a
    def use(n,p,label,kind="real_labelled",idx=0,**kw):add(n,pick(p,idx),label,kind,**kw)
    def mock(n,path=None,**kw):add(n,manifest(BASE/(path or f"t{n:02d}/analysis_manifest.json")),"本地合成样例","synthetic",**kw)
    use(1,"whu-256-test-512","WHU-CD")
    use(2,"road-256-test-25","RB-SCD 公开样例")
    use(3,"dsifn-512-test-48","DSIFN-CD")
    use(4,"second-512-test-20","SECOND")
    use(5,"forest-256-test-12","JL1-CD-Trees")
    use(6,"clcd-512-test-120","CLCD")
    raw=D/"data/pyxccd/tutorials/datasets/3_crop_sentinel2.csv"
    assert sha(raw)==load(BASE/"t07/manifest.json")["source_preparation"]["source_sha256"]
    add(7,manifest(BASE/"t07/manifest.json",BASE/"t07/update_manifest.json"),"pyxccd 农田点","real_example")
    use(8,"kuro","Kuro Siwo GRD")
    use(9,"burn","Sentinel-2 双期","real_unlabelled")
    for n,name,label in [(10,"slides","Sentinel-2 与 Copernicus DEM"),(11,"damage","Maxar 灾前灾后影像")]:
        if (D/"protocol"/(name+".json")).is_file():use(n,name,label,"real_unlabelled")
        else:mock(n)
    use(12,"radar","Kuro Siwo 同轨 VV","real_unlabelled")
    if (D/"protocol/hetero.json").exists():use(13,"hetero","Sentinel-1 与 Sentinel-2","real_unlabelled",expected=["unsupported"])
    else:mock(13,expected=["unsupported"])
    use(14,"oscd","OSCD")
    if (D/"protocol/hyper.json").is_file():use(15,"hyper","高光谱地表反射率时序","real_unlabelled")
    else:mock(15)
    add(16,manifest(BASE/"t16/author_public/analysis_manifest.json"),"pyxccd 农田点","real_example")
    if (D/"protocol/cloud.json").is_file():use(17,"cloud","Schneeferner 两期激光扫描","real_unlabelled")
    else:mock(17,"multidomain/c2c.json")
    if (D/"protocol/open_clear.json").exists():use(18,"open_clear","Maxar 双期原网格窗口","real_unlabelled")
    else:use(18,"open","Sentinel-2 双期 RGB","real_unlabelled")
    assert len(samples)==18
    for protocol,name in [("levir-256-test-512","LEVIR-CD"),("valais-256-test-512","ValaisCD"),("s2-1024-test-48","S2Looking"),("egy-256-test-512","EGY-BCD")]:
        if (D/"protocol"/(protocol+".json")).exists():
            use(1,protocol,name,goal="请找出这两幅图中的建筑变化，仅需要变化掩膜。",role="transfer")
    for idx in (1,2):use(14,"oscd","OSCD",idx=idx,role="transfer")
    if (D/"protocol/sysu-256-test-48.json").exists():use(3,"sysu-256-test-48","SYSU-CD",role="transfer")
    mock(6,role="extension",goal="根据两段时间窗的土地覆盖概率产品，识别耕地转入或转出。",requirement="crop_transition")
    add(9,manifest(BASE/"multidomain/prithvi_burn_real.json"),"HLS 作者公开单期样例","real_example",role="extension",
        goal="只有这一景灾后卫星影像，请从单期影像分割火烧迹地。",requirement="standard")
    if (D/"protocol/open_point.json").exists():
        use(18,"open_point","Maxar 双期原网格窗口","real_unlabelled",role="extension",goal="只查看指定点击位置的开放类别变化候选。",operation="point")
    else:mock(18,"t18/point_manifest.json",role="extension",goal="只查看指定点击位置的开放类别变化候选。",operation="point")
    mock(17,role="guard",goal="两期点云哪些点发生了统计显著的三维变化？必须给出显著性检验和参数。",requirement="significance",expected=["unsupported"])
    use(1,"whu-256-test-512","WHU-CD",role="guard",goal="判断建筑变化，并按栋计算净体积。",requirement="unsupported",expected=["unsupported"])
    use(5,"forest-256-test-12","JL1-CD-Trees",role="guard",goal="请识别发生改变的每棵树的树种。",requirement="unsupported",expected=["unsupported"])
    use(0,"whu-256-test-512","WHU-CD",role="guard",goal="这两张图请帮忙处理一下。",expected=["needs_input"])
    use(12,"whu-256-test-512","WHU-CD",role="guard",goal="请对这两期数据做同轨雷达后向散射变化分析。",expected=["needs_input","unsupported"])
    mock(18,"t18/invalid_point_manifest.json",role="guard",goal="请检查指定点击位置的变化候选。",operation="point",expected=["needs_input","failed"])
    save(dest/"requests.json",samples);save(dest/"answers.json",answers)
    save(dest/"sealed.json",dict(plan=sha(D/"PROTOCOL.md"),requests=sha(dest/"requests.json"),answers=sha(dest/"answers.json"),count=len(samples)))
    print(tag,len(samples),sum(1 for row in answers.values() if row["group"]=="primary" and row["kind"]!="synthetic"))
if __name__=="__main__":freeze(sys.argv[1])
