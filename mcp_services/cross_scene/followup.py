"""Extra, opt-in RSPi validation panels. All inference uses the existing adaptive workbench."""
from .tasks import (plan_one,run as original,root_for,load,pinned,D,sha,tools,Language,Each,Pool,
                    validate,mixed_key,close_run,check,save,BIFA,CF)
from collections import Counter
from mcp.server.fastmcp import FastMCP
import asyncio,argparse,hashlib,json,time,sys
from pathlib import Path

ROOT=D/"confirmation"
GUIDE="""
补充任务说明。按用户实际要收到的产物选择，不猜测数据来源。
请先判断结果表示哪种对象，再选任务编号。只要路网的范围用 T02，只要森林或林木覆盖的范围用 T05。
所有地物合并为一个变与不变的范围时用 T03。提到某类作为举例或明确不需要分类，不改变这一点。
需要变化前和变化后的类别、两期分类、语义或地物类别间的转移关系，属于 T04，operation=detect，requirement=standard。
只有专门监测农田、耕地、农业田块或者专门的土地覆盖概率转换产品才用 T06。仅要耕地发生变化的范围，哪怕有“变化”“转换”或“转变”，仍是 standard。明确要求用逐类概率数据做转换时，才用 crop_transition。不能只见到“土地”或“转换”就选 T06。
指定城市区域的多光谱变化（包括常规 13 波段卫星数据）用 T14。明确涉及高光谱、连续光谱立方的用 T15。
开放类别全图自动提取是 T18 的 automatic。用户指定点击位置时是 point。
上述说明不改变其他任务定义。除明确要求特定附加产品外，requirement 一律为 standard。不能为适应输入而简化需求，缺失产品或工具时交给现有检查处理。保持原有 JSON 结构。
"""
def digest(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()
def context(data,history):
    if "question" in data:return GUIDE,"contract"
    if data["task"]=="T03" and set(data.get("candidates",{}))=={BIFA,CF} and data.get("priority","balanced")=="balanced":
        check(set(history)=={BIFA,CF},"no approved reference")
        scores=json.dumps(history,ensure_ascii=False,sort_keys=True)
        return ("\n历史参考。两者在相同的 12 对已标注、同任务、同尺寸历史图像上，合并像素统计的变化类 F1 如下。\n"
          +scores+"\n综合优先级下应优先选择历史 F1 更高的合法候选。这些成绩不保证当前图片有同样精度。只输出原格式的 JSON。"),"history"
    return "","unchanged"

class Assisted:
    """The LLM receives only the document addendum, prior aggregate scores and normal request."""
    def __init__(self,language,history):
        self.language=language
        self.history=history
        self.events=[]
    def chat(self,messages):
        body=json.loads(messages[-1]["content"])
        check(len(messages)==2 and messages[0]["role"]=="system" and messages[1]["role"]=="user","unexpected prompt")
        prefix=messages[0]["content"]
        addendum,kind=context(body,self.history)
        msgs=[dict(messages[0],content=prefix+addendum),messages[1]]
        raw=self.language.chat(msgs)
        self.events.append(dict(type=kind,base=digest(prefix),effective=digest(prefix+addendum),
            extra=digest(addendum),data=digest(json.dumps(body,ensure_ascii=False,sort_keys=True)),response=digest(raw)))
        return raw

async def guided(name,batch,seal):
    cfg,root,receipt=root_for(name,batch,seal,"panels")
    check(cfg["type"]=="panel" and cfg["mode"]=="local" and not cfg["fixed"] and cfg["variant"]=="assisted","bad guided mode")
    history=load(pinned(ROOT/"history.json",cfg["history"]))["f1"]
    catalog=load(pinned(D/"protocol"/(name+".entries.json"),cfg["entries"]))
    order=sorted(catalog,key=mixed_key)
    check(order==cfg["order"] and len(order)==cfg["count"] and len(order)<=1200,"different panel")
    for v in catalog.values():validate(v)
    services,tools_by_id=tools()
    language=await asyncio.to_thread(Language,root)
    model=Assisted(language,history)
    llm=Each(model)
    rows={};status=Counter();receipt_guide={}
    begin=time.monotonic()
    try:
        interval=cfg["reset_after"]
        check(interval in (64,128,1024),"unbounded panel")
        for i in range(0,len(order),interval):
            dest=root/"services"/str(i);dest.mkdir(parents=True)
            pool=Pool(dest,services,tools_by_id)
            try:
                for k in order[i:i+interval]:
                    start=len(model.events)
                    row=await asyncio.to_thread(plan_one,pool,root/"live"/k,catalog[k],llm,dict(utility={}))
                    events=model.events[start:]
                    check(events and events[0]["type"]=="contract" and all(v["type"]!="contract" for v in events[1:]),"missing goal")
                    receipts=root/"live"/k/"prompt-evidence.json"
                    save(receipts,events)
                    receipt_guide[k]=sha(receipts)
                    rows[k]=dict(id=k,live=row,controls={})
                    save(root/"decisions"/(k+".json"),row)
                    status[row["status"]]+=1
                    if len(rows)%20==0 or len(rows)==1:
                        print("routed",len(rows),len(order),dict(status),file=sys.stderr,flush=True)
            finally:await pool.stop()
        check(list(rows)==order and llm.goals==len(order),"missing requests")
        save(root/"live.json",dict(order=list(rows),receipts={k:sha(root/"decisions"/(k+".json")) for k in rows},
             elapsed=time.monotonic()-begin,planner=llm.record()))
    finally:await asyncio.to_thread(language.close)
    records={}
    for k,r in rows.items():
        path=root/"records"/(k+".json");save(path,r);records[k]=sha(path)
    check((services,tools_by_id)==tools(),"catalog changed")
    return close_run(receipt,root,records,dict(mode="local",fixed=False,status=dict(status),controls={},
       live_sha256=sha(root/"live.json"),seconds=time.monotonic()-begin,planner=llm.record(),
       prompts=receipt_guide,history=cfg["history"],guide=digest(GUIDE)))
def build(info):
    app=FastMCP("rs_cross_scene_workbench")
    lock=asyncio.Lock()
    @app.tool()
    async def run_monitoring_panel(batch:str,experiment:str)->dict:
        """Run the named frozen study through the installed RSPi routing and detector services."""
        async with lock:
            check(experiment in info["monitoring"],"unknown registered study")
            key=info["monitoring"][experiment]
            dispatch=guided if experiment in info["assisted"] else original
            return await dispatch(experiment,batch,key)
    return app
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--sha256",required=True)
    args=parser.parse_args()
    cfg=load(pinned(ROOT/"release.json",args.sha256))
    pinned(D/"release/workbench.json",cfg["base"])
    for name,h in cfg["files"].items():pinned(Path(name),h)
    build(cfg).run(transport="stdio")
if __name__=="__main__":main()
