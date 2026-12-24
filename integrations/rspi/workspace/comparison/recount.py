"""Recheck the budget and the main contrast using only the Python standard library."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,heapq,math,statistics
ROOT=Path(__file__).resolve().parent
def verify(condition,explanation):
    if not condition:raise ValueError(explanation)
def priority(case):
    return int.from_bytes(hashlib.sha256(("scene-c-v1/"+case).encode()).digest()[:8],"big")
def read(file):
    with (ROOT/file).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def metrics(a):
    tp,fp,fn=a
    return dict(TP=tp,FP=fp,FN=fn,errors=fp+fn,f1=2*tp/(2*tp+fp+fn),iou=tp/(tp+fp+fn))
def benefit(row):
    return sum(int(row["base_"+col])-int(row["mean_"+col]) for col in ("FP","FN"))

def oracle_order(groups):
    """For the diagnostic oracle only, fit the best fixed priority order to test labels."""
    gains=defaultdict(lambda:[0]*16)
    for group in groups.values():
        mask=sum(1<<(int(r["position"])-1) for r in group)
        for r in group:gains[mask][int(r["position"])-1]+=benefit(r)
    best=[-10**15]*(1<<16)
    previous=[-1]*(1<<16)
    best[0]=0
    for prefix in range(1<<16):
        active=[v for mask,v in gains.items() if bin(prefix&mask).count("1")<2]
        for i in range(16):
            reached=prefix|(1<<i)
            if reached==prefix:continue
            score=best[prefix]+sum(v[i] for v in active)
            if score>best[reached] or (score==best[reached] and i<previous[reached]):
                best[reached],previous[reached]=score,i
    order=[]
    state=(1<<16)-1
    while state:
        i=previous[state]
        order.append(i+1)
        state^=1<<i
    return order[::-1]

def reconstruct(groups,meta,rows):
    history=read("validation.csv")
    verify(len(history)==len({r["case"] for r in history})==1024,"validation coverage")
    val=sorted((r for r in history if r["eligible"]=="1"),
               key=lambda r:(priority("history/"+r["parent"]),int(r["position"])))
    verify(len(val)==1023 and len({r["parent"] for r in val})==64,"validation count")
    gains=Counter()
    for r in val:gains[int(r["position"])]+=benefit(r)
    order=sorted(range(1,17),key=lambda i:-gains[i])
    verify(order==meta["fixed_order"],"validation ranking drift")
    def vector(r):
        return tuple(math.log1p(float(r[col])) for col in ("uncertain","area","entropy","soft","edge"))
    archive=[vector(r) for r in val]
    scale=[s if s>=1e-9 else 1 for s in map(statistics.pstdev,zip(*archive))]
    rewards=[benefit(r) for r in val]
    k=math.ceil(math.sqrt(len(val)))
    def estimate(row):
        x=vector(row)
        dist=[sum(((a-b)/s)**2 for a,b,s in zip(x,y,scale)) for y in archive]
        return sum(rewards[i] for i in heapq.nsmallest(k,range(len(val)),key=dist.__getitem__))/k
    accepted=[r for group in groups.values() for r in group]
    # Rank for all deployable policies using only first-pass features and validation history.
    for r in accepted:r["knn"]=estimate(r)
    def top(items,key,n):
        ranked=sorted(items,key=lambda r:(-float(r[key]),priority(r["case"])))
        return {r["case"] for r in ranked[:n]}
    def positions(slot_order):
        return {r["case"] for group in groups.values()
                for r in sorted(group,key=lambda r:slot_order.index(int(r["position"])))[:2]}
    all_ids={r["case"] for r in accepted}
    take={"all":all_ids,"base":set(),"fixed_2":positions(order),
          "uniform_2":positions([1,9,3,4,5,6,7,8,2,10,11,12,13,14,15,16])}
    for key in ("uncertain","area","knn"):
        take[key+"_2"]=set().union(*(top(group,key,2) for group in groups.values()))
        take["pool_"+key+"_2"]=top(accepted,key,256)
    take["pool_uncertain_8"]=top(accepted,"uncertain",1024)
    first=set().union(*(top(group,"uncertain",1) for group in groups.values()))
    take["uncertain_1"]=first
    take["pool_balanced_2"]=first|top([r for r in accepted if r["case"] not in first],"uncertain",128)
    # This one additional upper bound deliberately uses test outcomes.
    take["oracle"]=positions(oracle_order(groups))
    verify(set(take)==set(meta["methods"]),"unverified policy")
    for name,ids in take.items():
        verify(all(r[name]==str(int(r["case"] in ids)) for r in rows),"selection drift "+name)
    print("Reconstructed",len(take),"selection masks. Validation slots",order[:2],"and k =",k)

def intervals(meta,counts):
    parents=read("per-parent.csv")
    dist=defaultdict(list)
    for scheme,n in (("scene",128),("geo3km",16)):
        totals=[[0]*6 for _ in range(n)]
        for r in parents:
            i=int(r["scene" if scheme=="scene" else "group"])-1
            for j,v in enumerate(counts[r["scene"]]):totals[i][j]+=v
        dist[scheme]=[list(zip(*totals)),[],[]]
    with (ROOT/"resamples.csv").open(encoding="utf-8",newline="") as f:
        for scheme,*draw in csv.reader(f):
            weights=list(map(int,draw))
            cols,errors,pp=dist[scheme]
            verify(len(weights)==len(cols[0])==sum(weights) and min(weights)>=0,"invalid resample")
            a,b,c,x,y,z=(sum(w*v for w,v in zip(weights,col)) for col in cols)
            errors.append((b+c)-(y+z))
            pp.append(100*(2*x/(2*x+y+z)-2*a/(2*a+b+c)))
    def quantiles(sample):
        s=sorted(sample)
        verify(len(s)==5000,"resample count")
        out=[]
        for p in (.025,.975):
            t=p*(len(s)-1)
            lo=int(t)
            out.append(s[lo]+(t-lo)*(s[lo+1]-s[lo]))
        return out
    for scheme,(_,errors,pp) in dist.items():
        for metric,values in (("saved",errors),("f1pp",pp)):
            pair=quantiles(values)
            expected=meta["primary"][scheme][metric]
            verify(all(abs(a-b)<1e-8 for a,b in zip(pair,expected)),"interval drift "+metric)
            print(f"{scheme:8} {metric:6} 95% CI {pair[0]:+.5f} to {pair[1]:+.5f}")

def main():
    meta=json.loads((ROOT/"recount-meta.json").read_text())
    for path,h in meta["digests"].items():
        verify(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h,"changed input "+path)
    rows=read("windows.csv")
    verify(len(rows)==len({r["case"] for r in rows})==2048,"wrong number of windows")
    groups=defaultdict(list)
    for r in rows:
        if int(r["eligible"]):
            groups[r["parent"]].append(r)
    verify(len(groups)==128 and sum(map(len,groups.values()))==2042,"wrong coverage")
    methods=meta["methods"]
    total={k:Counter() for k in methods}
    wins=[]
    reconstruct(groups,meta,rows)
    paired={parent:[0]*6 for parent in groups}
    for parent,eligible in groups.items():
        err=Counter()
        for r in eligible:
            for k in methods:
                use=int(r[k])
                verify(use in (0,1),"invalid selection")
                prefix="mean" if use else "base"
                counts=[int(r[prefix+"_"+j]) for j in ("TP","FP","FN")]
                for col,v in zip(("TP","FP","FN"),counts):
                    total[k][col]+=v
                if k in ("fixed_2","uncertain_2"):
                    offset=0 if k=="fixed_2" else 3
                    for j,value in enumerate(counts):paired[parent][offset+j]+=value
                total[k]["calls"]+=use
                err[k]+=counts[1]+counts[2]
        wins.append(err["fixed_2"]-err["uncertain_2"])
    print("strategy               reviews    errors      F1          IoU")
    for k in methods:
        got=total[k]
        result=metrics([got["TP"],got["FP"],got["FN"]])
        expected=methods[k]
        verify(got["calls"]==expected["reviews"] and all(result[i]==expected[i] for i in result),"drift "+k)
        print(f"{k:<23} {got['calls']:>5}  {result['errors']:>8}  {result['f1']:>10.5%}  {result['iou']:>10.5%}")
    print("fixed_2 - uncertain_2",sum(wins),"pixels")
    print("better / same / worse",sum(v>0 for v in wins),sum(v==0 for v in wins),sum(v<0 for v in wins))
    intervals(meta,paired)
    print("All aggregate checks passed.")
if __name__=="__main__": main()
