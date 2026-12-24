"""Sum nonsecret token counts and outstanding reservations after the temporary relay exits."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,hashlib
D=Path(__file__).resolve().parent
B=D/"deepseek"
N={"dsprobe":9,"dsfresh":966,"dsmix":1087,"dsbase":966}
PRICES={"hits":4,"misses":200,"output":800}
UNIT=100_000_000
MAX=10*UNIT
METRICS=("input","output","hits","misses","upper","api","restored")
def check(ok):
    if not ok:raise ValueError("inconsistent token counts or spending limit")
def read(path):return json.loads(path.read_bytes())
def charge(v):
    check(all(type(v[k]) is int and v[k]>=0 for k in METRICS))
    check(v["input"]==v["hits"]+v["misses"] and v["output"]<=v["api"]*180)
    check(v["upper"]==sum(price*v[k] for k,price in PRICES.items()))
    check(v["restored"]<=v["api"])
def check_public(book,reports):
    check(book["unit"]==UNIT and book["cap"]==MAX and book["rates"]==PRICES)
    check(set(book["panels"])==set(N)==set(reports))
    total=Counter()
    for tag,n in N.items():
        row=book["panels"][tag];api=reports[tag]
        x=api["usage"]
        charge(x)
        check(x["api"]>=n and row["n"]==n and api["job"]==tag and row["usage"]==x)
        check(sum(api["served"].values())==x["api"] and row["choices"]==x["api"]-n)
        check(sum(row["failed"].values())==row["held"] and row["attempts"]==row["held"]+x["api"])
        check(0<=row["reserve"]<=MAX and bool(row["reserve"])==bool(row["held"]))
        check(row["maximum"]==x["upper"]+row["reserve"])
        total.update(x);total.update({k:row[k] for k in ("held","attempts","maximum","reserve","choices","n")})
    check(book["totals"]==dict(total))
    charge(total)
    check(total["n"]==3028 and total["maximum"]==total["upper"]+total["reserve"]<=980_000_000<=MAX)
    return dict(total)
def summarize(tags=N):
    ok={tag:Counter()for tag in tags}
    failures={tag:Counter()for tag in tags}
    held=Counter()
    seen=set();ids=Counter();finishes=defaultdict(Counter);answered=defaultdict(Counter)
    for f in (B/"billing").glob("*.json"):
        if f.name.split("-")[0] not in tags:continue
        row=read(f);uid=row["uid"];tag=uid.split("-")[0]
        check(tag in tags and f.name.startswith(uid+"-") and row["model"]=="deepseek-flash")
        check(row["reserve"]==(row["request_bytes"]+512)*200+180*800 and 0<=row["upper"]<=row["reserve"])
        if row["status"]=="held":
            check(row["upper"]==row["reserve"])
            held[tag]+=row["reserve"]
            cause=row.get("error")
            check(isinstance(cause,str) and len(cause)<=80 and cause.replace("_","").isalnum())
            failures[tag][cause]+=1
            continue
        check(row["status"]=="ok" and uid not in seen)
        check(uid.rsplit("-",1)[1] in ("0","1") and row["response"]==hashlib.sha256(row["raw"].encode()).hexdigest())
        seen.add(uid)
        ids[tag]+=int(uid.endswith("-0"))
        counted={k:row[k]for k in METRICS if k not in ("api","restored")}
        charge(dict(counted,api=1,restored=0))
        ok[tag].update(counted);ok[tag]["api"]+=1
        finishes[tag][row["finish"]]+=1;answered[tag][row["served"]]+=1
    panels={};total=Counter();reports={}
    for tag in tags:
        rec=read(B/(tag+".json"))
        path=D/"panels"/rec["batch"]
        api=read(path/"report/audit.json")
        reports[tag]=api
        check(read(path/"closed.json")["billing"]==api["usage"])
        ok[tag]["restored"]=api["usage"]["restored"]
        check(dict(ok[tag])==api["usage"] and ids[tag]==N[tag] and dict(answered[tag])==api["served"])
        check(sum(finishes[tag].values())==ok[tag]["api"])
        n=N[tag];x=ok[tag];failed=sum(failures[tag].values())
        extra=dict(n=n,choices=x["api"]-n,held=failed,reserve=held[tag],attempts=x["api"]+failed,maximum=x["upper"]+held[tag])
        panels[tag]=dict(**extra,failed=dict(failures[tag]),usage=dict(x),finishes=dict(finishes[tag]))
        total.update(x);total.update(extra)
    return dict(panels=panels,cap=MAX,unit=UNIT,rates=PRICES,totals=dict(total)),reports
def build():
    check(not (B/"relay.json").exists())
    book,reports=summarize()
    total=check_public(book,reports)
    check(sum(1 for _ in (B/"billing").glob("*.json"))==total["attempts"])
    name=B/"usage.json"
    if not name.exists():name.write_text(json.dumps(book,indent=2,sort_keys=True)+"\n")
    check(read(name)==book)
    print("有效回复",total["api"],"无回执预留",total["held"],"高峰上界含预留",f'{total["maximum"]/UNIT:.8f}')
    return book
if __name__=="__main__":build()
