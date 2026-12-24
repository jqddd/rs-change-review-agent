"""Offline task interpretation and a separate frozen, label-blind image router."""
from pathlib import Path
import os,sys,subprocess,json,hashlib,re,time,select
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parents[3]/"cross_scene"
LE="rs_tinycd_detect_buildings"
WH="rs_tinycd_whu_detect_buildings"
SN="rs_snunet_c16_detect_buildings"
def describe(before,after):
    """Use only the supplied pixels, without path tokens, labels or domain names."""
    values=[];imgs=[]
    for p in [before,after]:
        with Image.open(p) as im:
            assert im.mode=="RGB" and im.size==(256,256)
            a=np.asarray(im,dtype=np.float32)/255.
        gray=a@np.array([.299,.587,.114],dtype="f")
        channels=a.transpose(2,0,1)
        red,green,blue=channels
        vector=[]
        for x in (*channels,gray,red-green,green-blue,a.max(-1)-a.min(-1)):
            vector.extend([x.mean(),x.std()])
        for step in [1,2,4,8,16,32]:
            edges=(np.abs(gray[:,step:]-gray[:,:-step])+np.abs(gray.T[:,step:]-gray.T[:,:-step]))/2
            vector.extend([edges.mean(),edges.std(),(edges>.12).mean()])
        vector.extend([(gray<.1).mean(),(gray>.9).mean()])
        values.append(vector);imgs.append(gray)
    diff=np.abs(imgs[0]-imgs[1])
    feature=np.r_[values[0],values[1],np.abs(np.subtract(*values)),diff.mean(),diff.std(),(diff>.2).mean()]
    if not np.isfinite(feature).all():raise ValueError("invalid visual features")
    return feature.tolist()
def match(memory,x):
    a=np.asarray(memory["features"],dtype=float)
    scale=np.maximum(a.std(0),.002)
    distances=np.sqrt(np.mean(((a-np.asarray(x))/scale)**2,axis=1))
    k=min(15,len(distances))
    idx=np.argsort(distances,kind="stable")[:k]
    weight=1/np.maximum(.025,distances[idx])
    weights=np.bincount(np.asarray(memory["classes"])[idx],weights=weight,minlength=len(memory["profiles"]))
    weights/=weights.sum()
    return weights,idx,float(distances[idx[0]])
def choose(memory,x,available):
    weights,idx,gap=match(memory,x)
    scores={tool:float(weights@np.array(v)) for tool,v in memory["utility"].items() if tool in available}
    if not scores:raise ValueError("No profiled candidate")
    tool=max(scores,key=lambda s:(scores[s],s==LE,s))
    return dict(tool=tool,reason="使用已冻结的验证样本，按相邻影像特征和候选的参考表现选择。",strategy=memory["strategy"],
            supported_tools=sorted(scores),expected_values=scores,similarity_mass=weights.tolist(),
            nearest=float(gap),neighbours=idx.tolist())
def rule(text):
    """Diagnostic baseline only. It is never invoked as a fallback for a failed language model."""
    rules=[(17,"点云|最近邻距离"),(15,"高光谱|波谱立方"),(13,"异构|跨传感器|光学.*雷达|雷达.*光学"),
           (11,"建筑.*(?:毁损|损毁|受损|灾损|损伤)|灾后.*建筑"),(7,"在线|增量监测|更新监测"),
           (16,"历史观测|历史点|断点|时序分段"),(8,"洪水|淹没|积水|常年水体"),(9,"燃烧|火烧|火灾|烧毁"),
           (10,"滑坡|边坡失稳"),(12,"后向散射|同轨雷达|SAR|合成孔径雷达"),(14,"多光谱|十三个波段"),
           (18,"开放类别|点击位置|自动.*候选|指定.*位置|不指定.*类别"),
           (6,"耕地|农田|土地覆盖概率"),(4,"转移图|地类|语义|转成.*类"),(3,"二值|不区分|混合地物"),
           (2,"道路|路网|路段|公路"),(5,"森林|林地|树木|树种|树冠"),(1,"建筑|房屋|楼房")]
    n=next((n for n,p in rules if re.search(p,text,re.I)),0)
    op="chain" if n==7 and re.search("先.*再|先.*后续",text) else ("update" if "更新" in text else "initialize") if n==7 else ("point" if re.search("指定点击|指定位置|这个点",text) else "automatic") if n==18 else "detect"
    req="standard"
    if re.search("树种|体积|仅.*二值.*新增方向",text):req="unsupported"
    elif n==17 and "显著" in text:req="significance"
    elif n==9 and re.search("燃烧指数差|dNBR",text,re.I):req="dnbr"
    elif n==6 and "概率" in text:req="crop_transition"
    elif n==15 and "向量" in text:req="cva"
    elif n==8 and "坡度" in text:req="new_flood"
    return dict(task=f"T{n:02d}" if n else "unknown",operation=op,requirement=req,priority="balanced",reason="离线关键词基线，仅作接口诊断。")
class Language:
    def __init__(self,root):
        weight=D/"planner/weights/model.safetensors"
        with weight.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()=="2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"
        self.log=(root/"planner.log").open("a")
        self.proc=subprocess.Popen([str(D/"planner/env/bin/python"),"-I","-B","-u",str(D/"local_model.py")],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,cwd=D,encoding="utf-8",
            env=dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin",HOME=str(D/"planner/home"),
                     TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false"))
    def chat(self,messages):
        self.proc.stdin.write(json.dumps(messages,ensure_ascii=False)+"\n");self.proc.stdin.flush()
        if not select.select([self.proc.stdout],[],[],300)[0]:raise RuntimeError("local planner timeout")
        result=json.loads(self.proc.stdout.readline())
        return result["text"]
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=12)
            except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait(timeout=12)
        self.log.close()
class Planner:
    def __init__(self,model,memory,inputs):
        self.model=model
        self.memory=memory
        self.inputs=inputs
        self.calls=[]
    def chat(self,messages):
        data=json.loads(messages[-1]["content"])
        start=time.monotonic()
        if "question" in data:
            assert set(data)=={"question","inputs"}
            assert "/" not in json.dumps(data["inputs"])
            mode="qwen-local" if self.model else "rules"
            raw=self.model.chat(messages) if self.model else json.dumps(rule(data["question"]),ensure_ascii=False)
        else:
            options=data["candidates"]
            # Historical held-out accuracy is unavailable to both planners.
            assert all(not v.get("reference") for v in options.values())
            if data["task"]=="T01" and set(self.memory["utility"])&set(options):
                mode="visual"
                raw=json.dumps(choose(self.memory,describe(self.inputs["before"],self.inputs["after"]),options),ensure_ascii=False)
            elif self.model:
                mode="qwen-local"
                raw=self.model.chat(messages)
            else:
                mode="rules"
                raw=json.dumps(dict(tool=sorted(options)[0],reason="诊断基线按工具标识排序选第一个。"),ensure_ascii=False)
        self.calls.append(dict(mode=mode,prompt_sha256=hashlib.sha256(messages[0]["content"].encode()).hexdigest(),
                               data=data,raw=raw,seconds=time.monotonic()-start))
        return raw
