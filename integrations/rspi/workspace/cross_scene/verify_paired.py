"""Independently check component comparisons from public, per-request integer tables."""
from pathlib import Path
from collections import defaultdict,Counter
import math,sys,hashlib,json,shutil,tempfile
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import paired_math as pm
from confirm_math import read
need=pm.need

def doc(p):return json.loads(p.read_text(encoding="utf8"))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(x,y):need(math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-11),"independent arithmetic disagrees")
def alternate(samples,result,draws):
    # Source order, goal weights, phase contrasts and aggregation implemented separately.
    codes=("base","guide","memory","both")
    goals=("road","land256","land512","semantic","forest","forest480","crop")
    weights=(.2,.1,.1,.2,.1,.1,.2)
    def estimate(a,b,c,d):
        return dict(memory_without_guide=c-a,memory_given_guide=d-b,guide_without_memory=b-a,
                    guide_given_memory=d-c,both_vs_base=d-a,interaction=(d-b)-(c-a))
    matrix=defaultdict(dict)
    for r in samples:
        if r["binary_available"]=="True":
            v=[int(r[f]) for f in ("tp","fp","fn","tn")]
            need(min(v)>=0 and sum(v)==int(r["side"])**2,"wrong confusion matrix")
            matrix[r["id"]][r["arm"]]=v
    common={k:v for k,v in matrix.items()if len(v)==4}
    target=result["primary"]
    need(len(common)==target["n"],"wrong four-way support")
    if "undefined" in target:return
    source={r["id"]:(r["domain"],r["parent"]) for r in samples}
    sums=defaultdict(lambda:defaultdict(lambda:[[0,0,0]for _ in codes]))
    for k,group in common.items():
        d,p=source[k]
        for j,arm in enumerate(codes):
            for i in range(3):sums[d][p][j][i]+=group[arm][i]
    a=[0.]*4
    for d,w in zip(goals,weights):
        for j in range(4):
            u,v,r=map(sum,zip(*(arr[j] for arr in sums[d].values())))
            a[j]+=w*(2*u/(2*u+v+r))
    for j,key in enumerate(codes):close(a[j],target["macro"][key])
    for key,val in estimate(*a).items():close(val,target["delta"][key])
    if not draws:return
    import numpy as np
    rnd=np.random.default_rng(20261224)
    stats=np.zeros((draws,4),float)
    for d,w in zip(goals,weights):
        pack=np.asarray([sums[d][k] for k in sorted(sums[d])],dtype=np.int64)
        n=len(pack)
        need(result["bootstrap"]["units"][d]==n,"parent count")
        ids=rnd.integers(0,n,size=(draws,n))
        times=np.zeros((draws,n),dtype=np.int64)
        np.add.at(times,(np.arange(draws)[:,None],ids),1)
        z=(times@pack.reshape(n,-1)).reshape(draws,4,3)
        tp,fp,fn=np.moveaxis(z,-1,0)
        with np.errstate(invalid="ignore",divide="ignore"):
            stats+=w*np.where(tp+fn>0,2*tp/(2*tp+fp+fn),np.nan)
    for tag,array in estimate(*stats.T).items():
        valid=array[np.isfinite(array)]
        est=result["bootstrap"]["effects"][tag]
        need(len(valid)==est["included"],"different resample size")
        if len(valid):
            lo,hi=np.percentile(valid,(2.5,97.5))
            close(lo,est["low"]);close(hi,est["high"])
def read_all(root=BASE,draws=0):
    local=(root/"paired/lock.json").exists()
    here=root/"paired" if local else root
    lock_file=here/("lock.json" if local else "paired-lock.json")
    lock=doc(lock_file)
    need(digest(lock_file)=="7950e939ef0871eda6a6ff94b9d98388cfeedef4f9c4625bf5d8394e1a031c22","changed paired registration")
    need(lock["parent"]==digest(root/("confirmation/analysis-lock.json" if local else "analysis-lock.json")),"analysis source changed")
    for name in ("paired_math.py","confirm_math.py","contribution.py"):
        need(digest(root/name)==lock["files"][name],"different "+name)
    need(digest(root/("protocol/PAIRED.md" if local else "PAIRED.md"))==lock["files"]["protocol/PAIRED.md"],"paired study changed")
    with tempfile.TemporaryDirectory() as tmp:
        for kind,tag in (("factors","fresh"),("joined","development")):
            if local:ref=root/"confirmation"/tag
            else:
                ref=Path(tmp)/tag;ref.mkdir()
                for f in ("counts.csv","requests.csv"):
                    shutil.copyfile(root/(tag+"-"+f),ref/f)
            proof=doc(here/(kind+"-evidence.json"))
            need(proof["analysis"]==digest(lock_file) and proof["jobs"]==lock["jobs"],"wrong comparison")
            need(proof["decisions"]==digest(here/(kind+".csv")) and proof["reference"]==digest(ref/"requests.csv"),"corrupt comparison data")
            need(proof["source"]==lock["files"]["paired_score.py"],"score reader mismatch")
            for mode,e in proof["executions"].items():
                if not mode.startswith("next"):need(e["pin"]==lock["jobs"][mode],"wrong job digest")
                need(e["batch"]==proof["web"][mode]["batch"],"missing RSPi release")
            need(len({v["order_sha256"] for v in proof["executions"].values()})==1,"different request sequence")
            expected=doc(here/(kind+"-results.json"))
            if not draws:expected.pop("bootstrap",None)
            rec=pm.evaluate(here,kind,ref,draws)
            need(expected==rec,"unmatched "+kind+" statistics")
            samples=read(here,kind+".csv")
            if kind=="factors":
                alternate(samples,rec,draws)
                for a,v in rec["delivery"].items():need(v["binary_available"]["n"]==proof["equal"][a],"incomplete equality")
                print("四种调度的共同样本",rec["primary"]["n"],"对。复算任务交付、宏 F1 与交互项。")
            else:
                for a in ("original","rules"):
                    need(sum(r["arm"]==a and r["equal_to_split"]=="True" for r in samples)==proof["equal"].get(a,0),"agreement count")
                print("九类同序复验",rec["n"],"条，各组按目标交付",{k:v["correct_delivery"]["n"] for k,v in rec["delivery"].items()})
if __name__=="__main__":read_all(draws=5000 if "--bootstrap" in sys.argv else 0)
