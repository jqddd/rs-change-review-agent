"""Standard-library verification for the first 100 completed rows only."""
from pathlib import Path
import csv,math,hashlib,json,sys
from collections import defaultdict,Counter
HERE=Path(__file__).resolve().parent
def need(x):
    if not x:raise ValueError("prefix evidence changed")
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def verify(p):
    x=json.loads((p/"results.json").read_bytes())
    dr=read(p/"decisions.csv");counts=read(p/"counts.csv")
    order=[r["id"] for r in dr]
    need(order==x["order"] and len(order)==len(set(order))==100)
    need(sorted(order,key=lambda k:hashlib.sha256(("monitoring-mixed-workbench-v1/"+k).encode()).digest())==order)
    stats=defaultdict(dict)
    groups=defaultdict(list)
    for r in dr:groups[r["domain"]].append(r["id"])
    need({d:len(keys) for d,keys in groups.items()}==x["main"]["counts"])
    for r in counts:
        k=r["id"];a=r["method"]
        en=tuple(int(r[z])for z in ("tp","fp","fn","tn"))
        need(k in groups[r["domain"]] and a not in stats[k] and min(en)>=0)
        need(sum(en)==(512 if r["domain"] in {"land512","semantic","crop"} else 256)**2)
        stats[k][a]=en
    need(all(b["deepseek"]==b["table_bifa"] for b in stats.values()))
    def measure(keys,m):
        t,f,n,u=map(sum,zip(*(stats[k][m]for k in keys)))
        return 2*t/(2*t+f+n)
    scores={}
    for a in ["deepseek","table_bifa","table_cf",*[f"fixed_{i:02d}" for i in range(1,13)]]:
        data={d:measure(keys,a)for d,keys in groups.items()}
        scores[a]=(data["road"]+data["crop"]+data["semantic"]+
             (data["forest"]+data["forest480"])/2+(data["land256"]+data["land512"])/2)/5
        need(math.isclose(scores[a],x["main"]["summary"][a]["macro"],abs_tol=1e-12))
    best=max((k for k in scores if k.startswith("fixed_")),key=scores.get)
    need(best==x["main"]["checks"][0]["best"])
    need(all(sum(r[z]=="True" for r in dr)==x["total"][key]for key,z in (("correct","delivery"),("auto","automatic"))))
    for m in ("agent","original","rules"):
        need(sum(r[m+"_delivery"]=="True" for r in dr)==x["delivery"][m]["correct_delivery"])
        need(sum(m in d for d in stats.values())==x["delivery"][m]["binary_available"])
    mixed={m:list(k for k in order if m in stats[k]) for m in ("agent","rules","original")}
    pooled={m:dict(n=len(keys),agent=measure(keys,"deepseek"),other=measure(keys,m)) for m,keys in mixed.items()}
    need(all(stats[k]["agent"]==stats[k]["deepseek"]for k in mixed["agent"]))
    print(f'100 对完成复核。DeepSeek {scores["deepseek"]:.4%}，{best} {scores[best]:.4%}。')
    return pooled
if __name__=="__main__":
    folder=HERE/"deepseek/sample100" if (HERE/"deepseek/sample100").exists() else HERE
    print(verify(folder))
