"""Verify the two extra RSPi arms from original integer counts. No network or model required."""
from pathlib import Path
import hashlib,sys,json,math,tempfile,shutil,csv
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import confirm_math as calc
BASE=Path(__file__).resolve().parent
def demand(value,message):
    if not value:raise ValueError(message)
def doc(path):return json.loads(path.read_text(encoding="utf8"))
def file_sum(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def close(a,b):demand(math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11),"paired summary disagrees")
def strip_boot(report):
    for key in ("primary","matched","keywords"):report[key].pop("bootstrap",None)
def independently_check(parent,docu,draws):
    lookup=defaultdict(dict);parents={};source={}
    for r in calc.read(parent,"counts.csv"):
        key=r["id"];method=r["method"];domain=r["domain"]
        values=tuple(int(r[term])for term in ("tp","fp","fn"))
        demand(min(values)>=0 and method not in lookup[key],"invalid confusion record")
        lookup[key][method]=values
        source[key]=domain;parents[key]=r["parent"]
    order=["road","land256","land512","semantic","forest","forest480","crop"]
    goals=[["road"],["land256","land512"],["semantic"],["forest","forest480"],["crop"]]
    if "forest480" not in set(source.values()):
        order.remove("forest480")
        goals[3].remove("forest480")
    demand(set(order)==set(source.values()),"different source inventory")
    fixed=[f"fixed_{i:02d}"for i in range(1,13)]
    primary=docu["primary"]
    keys={k for k,rows in lookup.items() if "agent" in rows}
    demand(len(keys)==primary["n"],"wrong primary cohort")
    def metric(v):
        t,p,q=v
        return 2*t/(2*t+p+q)
    for m in ["agent",*fixed,"table_bifa","table_cf","strict_vote","tie_vote"]:
        by=defaultdict(list)
        for k in keys:by[source[k]].append(lookup[k][m])
        fs={d:metric(tuple(sum(col)for col in zip(*values))) for d,values in by.items()}
        v=sum(sum(fs[d] for d in g)/len(g) for g in goals)/5
        close(v,primary["summary"][m]["macro"])
    best=max(fixed,key=lambda m:primary["summary"][m]["macro"])
    main=primary["checks"][0]
    close(primary["summary"]["agent"]["macro"]-primary["summary"][best]["macro"],main["gap"])
    if not draws:return
    import numpy as np
    rng=np.random.default_rng(20261224)
    terms=[];model=["agent",*fixed]
    for d in order:
        bank=defaultdict(lambda:np.zeros((len(model),3),np.int64))
        for k in keys:
            if source[k]==d:
                bank[parents[k]]+=np.asarray([lookup[k][m] for m in model])
        data=np.asarray([bank[p] for p in sorted(bank)])
        n=len(data)
        demand(n==primary["bootstrap"]["units"][d],"different bootstrap unit")
        indices=rng.integers(0,n,size=(draws,n))
        freq=np.zeros((draws,n),dtype=np.int64)
        np.add.at(freq,(np.arange(draws)[:,None],indices),1)
        batch=(freq@data.reshape(n,-1)).reshape(draws,len(model),3)
        num,fp,fn=np.moveaxis(batch,-1,0)
        w=next(1/(5*len(g)) for g in goals if d in g)
        with np.errstate(divide="ignore",invalid="ignore"):
            terms.append(w*np.where(num+fn>0,2*num/(2*num+fp+fn),np.nan))
    numbers=np.stack(terms).sum(axis=0)
    diff=numbers[:,0]-np.max(numbers[:,1:],axis=1)
    valid=diff[np.isfinite(diff)]
    ci=primary["bootstrap"]["best"]
    demand(len(valid)==ci["included"] and draws==primary["bootstrap"]["draws"],"different number of resamples")
    if len(valid):
        lo,hi=np.percentile(valid,(2.5,97.5));close(float(lo),ci["low"]);close(float(hi),ci["high"])
def directory(source,phase,draws):
    receipt=doc(source/"evidence.json")
    demand(file_sum(source/"counts.csv")==receipt["counts"] and file_sum(source/"requests.csv")==receipt["requests"],"record file changed")
    out=calc.summarize(source,draws)
    prior=doc(source/"results.json")
    if not draws:strip_boot(prior)
    demand(prior==out,"inconsistent summary")
    demand(out["n"]==(966 if phase=="fresh" else 593),"new RGB sample count")
    demand(out["contacts"]==(966 if phase=="fresh" else 1087),"wrong request count")
    demand(receipt["overlap"]==(0 if phase=="fresh" else 12),"wrong history intersection")
    demand(receipt["shuffle_switches"]==(713 if phase=="fresh" else 882),"different source order")
    demand(receipt["equality"]["independent_controls"]==(3544 if phase=="fresh" else 2184),"wrong model count")
    independently_check(source,out,draws)
    main=out["primary"]["checks"][0]
    name="新样本复验" if phase=="fresh" else "九类混排中的 RGB 回测"
    print(f'{name}　{out["primary"]["n"]}/{out["n"]} 对图，宏 F1 {main["agent"]:.4%}，尺寸固定 {main["fixed"]:.4%}，相差 {main["gap"]*100:+.4f} 个百分点。')
    if draws:
        ci=out["primary"]["bootstrap"]["best"]
        print(f'两种重抽计算一致，95% 区间 [{ci["low"]*100:+.4f}, {ci["high"]*100:+.4f}] 个百分点。')
    return out
def check_both(root=BASE,draws=0):
    with tempfile.TemporaryDirectory() as tmp:
        groups={}
        for tag in ("fresh","development"):
            direct=root/"confirmation"/tag
            if direct.exists():folder=direct
            else:
                folder=Path(tmp)/tag;folder.mkdir()
                for f in ("counts.csv","requests.csv","results.json","evidence.json"):
                    shutil.copyfile(root/(tag+"-"+f),folder/f)
            directory(folder,tag,draws)
            groups[tag]=[r for r in calc.read(folder,"requests.csv")if r["arm"]=="agent"]
        fresh,dev=groups["fresh"],groups["development"]
        for key in ("question","id"):
            demand(not set(r[key] for r in fresh)&set(r[key]for r in dev),"overlap between cohorts")
        demand(len({r["question"] for r in fresh})==50 and len({r["question"] for r in dev})==41,"wording inventory")
if __name__=="__main__":
    check_both(draws=5000 if "--bootstrap" in sys.argv[1:] else 0)
