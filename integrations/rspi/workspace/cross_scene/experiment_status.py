"""Local read-only overview. No network clients, credentials, labels or model imports."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import re,json,sys,time
D=Path(__file__).resolve().parent
NAMES={"nextcontrol":"新图规则与固定组","nextbase":"Qwen 新图原调度","nextagent":"Qwen 新图改进","dsprobe":"DeepSeek 九类试跑",
    "dsfresh":"DeepSeek 新图改进","dsmix":"DeepSeek 九类混排","dsbase":"DeepSeek 新图原调度",
    "nextmix":"Qwen 九类改进","joinedbase":"Qwen 九类原调度","joinedrule":"规则九类同序","tinyfixed":"TinyCD 两轮固定",
    "guideonly":"Qwen 只加产物说明","memoryonly":"Qwen 只加历史成绩"}
def doc(p):return json.loads(p.read_bytes())
def overview(root):
    found={}
    for file in sorted((root/"logs").glob("batch-*.log"),key=lambda p:p.stat().st_mtime):
        if file.is_symlink():continue
        with file.open("r",encoding="utf8",errors="replace") as f:line=f.readline(260)
        m=re.fullmatch(r"RSPi rs_cross_scene_workbench ([a-z]+) ([a-f0-9]{16})",line.strip())
        if not m:continue
        name,batch=m.groups()
        if name in NAMES and file.stem=="batch-"+batch:found[name]=(batch,file)
    for name,title in NAMES.items():
        job=doc(root/"protocol"/(name+".job.json"))
        total=job["count"];batch,log=found.get(name,(None,None))
        if batch is None:
            yield name,title,0,total,"尚未启动"
            continue
        work=root/"panels"/batch
        web=root/"logs"/("web-"+name+".json")
        if web.is_file() and doc(web)["batch"]==batch and (work/"report/published.json").is_file():
            closure=doc(work/"closed.json")
            n=len(closure["receipts"])
            if n!=total or closure["name"]!=name or closure["batch"]!=batch:raise ValueError("回执数不一致")
            status="已登记"
        else:
            n=sum(1 for x in (work/"decisions").glob("*.json") if not x.is_symlink())
            text=log.read_text(errors="replace")[-1600:]
            if re.search("Traceback|Error:|Aborted|fatal:",text):status="需检查记录"
            elif (work/"closed.json").exists():status="正在核验和登记"
            elif n==total:status="等待全部输出核验"
            else:status="已有逐条记录"
            if time.time()-log.stat().st_mtime>900:status+="，最近 15 分钟日志未更新"
        yield name,title,n,total,status
def budget(root):
    count=Counter();total=0
    for file in (root/"deepseek/billing").glob("*.json"):
        if file.is_symlink():raise ValueError("记录格式异常")
        row=doc(file)
        if row["status"] not in ("ok","reserved","held") or type(row["upper"]) is not int or row["upper"]<0:raise ValueError("计费记录不完整")
        total+=row["upper"];count[row["status"]]+=1
    return total,count
def run():
    print("本机 RSPi 工作台 · "+datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"))
    print("以下是保存了运行记录的请求数，包含待复核和未成功的请求。")
    for name,title,n,total,status in overview(D):
        print(f'{title}　{n:,}/{total:,}　{status}')
    amount,stats=budget(D)
    if amount:
        print(f'官方 DeepSeek 有效回复 {stats["ok"]:,} 次，未确认 {stats["held"]} 次，调用中 {stats["reserved"]} 次。')
        print(f'按高峰价估计，含预留上界 {amount/100_000_000:.8f} 元，授权 10 元。以平台账单为准。')
    for tag,label in (("sample100","前 100 条"),("dsfresh","整批新图"),("dsmix","九类中的光学图"),("dsbase","新图原调度")):
        folder=D/"deepseek"/tag
        if not (folder/"results.json").is_file():continue
        x=doc(folder/"results.json")
        if tag=="sample100":part=x["main"]
        elif (folder/"evidence.json").is_file():part=x["primary"]
        else:continue
        s=part["checks"][0]
        print(f'DeepSeek {label}以 {part["n"]} 对图计算宏 F1，{s["agent"]:.2%} 对同一批最强尺寸固定 {s["fixed"]:.2%}。')
    print("前 100 条包含在整批新图内。查看进度不会发出 API 请求。")
if __name__=="__main__":run()
