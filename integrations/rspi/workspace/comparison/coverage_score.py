"""Exploratory one-per-parent floor plus shared slots. No changes to main decisions."""
from rebudget import *
from score import stats,outcomes
from mcp_services.scene_c.coverage_policy import covered

def study():
    frozen()
    a=np.load(D/"first_pass.npz",allow_pickle=False)
    d=np.load(D/"counts.npz",allow_pickle=False)
    ref=load(D/"results.json")
    check(ref["counts_sha256"]==digest(D/"counts.npz"),"counts drift")
    val=np.load(D/"validation.npz",allow_pickle=False)
    vkeys=[case_id("val",n,i) for n in range(1,len(val["ok"])+1) for i in range(16)]
    vmask=covered(val["x"],val["ok"],vkeys)
    vg=gain(val)
    val_savings=dict(balanced=int((vg*vmask).sum()))
    for name,pool in [("per_scene",False),("shared",True)]:
        v=choose(val["x"],val["ok"],vkeys,"uncertain",2,pooled=pool)
        val_savings[name]=int((vg*v).sum())
    x,ok,keys=(a[k] for k in ("x","ok","keys"))
    chosen=covered(x,ok,keys)
    name="pool_balanced_2"
    library=load(D/"library.json")["sizes"]["64"]
    base=d["base"]
    delta=d["mean"]-base
    first=choose(x,ok,keys,"uncertain",1)
    own=outcomes(base,d["mean"],first)
    remaining=ok&~first
    extra=sorted_windows(x,remaining,keys,library,"uncertain")
    expected=outcomes(base,d["mean"],chosen)
    np.savez(D/"coverage-decisions.npz",pool_balanced_2=chosen)
    result=stats(base,expected,d["gt"],ok,chosen)
    masks=np.load(D/"decisions.npz",allow_pickle=False)
    paired=Paired(coordinates(128))
    checks={}
    for unit,weight in paired.w.items():
        w=np.vstack([np.ones(len(ok),int),weight])
        proposal=w@own.sum(axis=1)+pooled_delta(w,extra,delta,remaining,per_parent=1)
        check(np.array_equal(proposal[0],expected.sum(axis=(0,1))),"bad coverage bootstrap")
        c1=summary(proposal)
        checks[unit]={}
        for refkey in ["base","fixed_2","uncertain_2","pool_uncertain_2","pool_knn_2","all"]:
            if refkey.startswith("pool_"):
                ranks=sorted_windows(x,ok,keys,library,refkey.split("_")[1])
                counts=w@base.sum(axis=1)+pooled_delta(w,ranks,delta,ok)
            else:
                counts=w@outcomes(base,d["mean"],masks[refkey]).sum(axis=1)
            c0=summary(counts)
            diff=c0["errors"]-c1["errors"]
            gainf1=100*(c1["f1"]-c0["f1"])
            checks[unit][name+" vs "+refkey]=dict(saved=int(diff[0]),error_ci=interval(diff[1:]),
                        f1pp=float(gainf1[0]),f1pp_ci=interval(gainf1[1:]),rel_ci=interval((diff/c0["errors"])[1:]))
    details=dict(validation_saved=val_savings,metrics=result,decision_pin=digest(D/"coverage-decisions.npz"),
           plan=digest(D/"COVERAGE.md"),policy=digest(S/"mcp_services/scene_c/coverage_policy.py"),
           source=digest(D/"results.json"),annotation="post-hoc, one reserved and remaining slots shared",**checks)
    save(D/"coverage-results.json",details)
    print(val_savings,result)
    for k,comp in checks["geo3km"].items():
        print(k,comp["saved"],comp["error_ci"])
if __name__=="__main__":study()
