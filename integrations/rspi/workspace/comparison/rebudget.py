"""Bootstrap pooled sorting with a fresh quota per resampled group of scenes."""
from paired import *
from mcp_services.scene_c.review_policy import score

def sorted_windows(x,ok,keys,lib,method):
    s=score(x,method,lib).ravel()
    ties=np.array([priority(str(k)) for k in keys],np.uint64)
    order=np.lexsort((ties,-s))
    return order[ok.ravel()[order]]

def pooled_delta(w,rank,difference,ok,per_parent=2):
    # A repeated parent contributes repeated copies of its windows. Reassign the cap
    # from highest score to lowest instead of reweighting the old selected set.
    count=np.minimum(per_parent,ok.sum(axis=1))
    delta=difference.reshape(-1,3)[rank]
    result=[]
    for i in range(0,len(w),100):
        weights=w[i:i+100]
        cap=weights@count
        copies=weights[:,rank//16]
        upto=np.cumsum(copies,axis=1)
        selected=np.clip(cap[:,None]-upto+copies,0,copies)
        check(np.array_equal(selected.sum(axis=1),cap),"bad bootstrap review budget")
        result.append(selected@delta)
    return np.concatenate(result,axis=0)

def resample():
    frozen()
    d=np.load(D/"counts.npz",allow_pickle=False)
    r=load(D/"results.json")
    check(r["counts_sha256"]==digest(D/"counts.npz"),"changed error counts")
    a=np.load(D/"first_pass.npz",allow_pickle=False)
    masks=np.load(D/"decisions.npz",allow_pickle=False)
    lib=load(D/"library.json")["sizes"]["64"]
    ok,x,keys=a["ok"],a["x"],a["keys"]
    base=d["base"]
    delta=d["mean"]-base
    ranks={m:sorted_windows(x,ok,keys,lib,m) for m in ("uncertain","knn","area")}
    info={}
    for unit,ids in (("scene",np.arange(len(ok))),("geo3km",coordinates(len(ok)))):
        w=np.vstack([np.ones(len(ok),int),weights(ids)])
        counts={k:w@np.where(masks[k][...,None],d["mean"],base).sum(axis=1)
                for k in ("fixed_2","uncertain_2","base","all","area_2","knn_2")}
        for method,rank in ranks.items():
            k="pool_"+method+"_2"
            counts[k]=counts["base"]+pooled_delta(w,rank,delta,ok)
            check(np.array_equal(counts[k][0],np.where(masks[k][...,None],d["mean"],base).sum(axis=(0,1))),
                  "bootstrap point mismatch")
        info[unit]={}
        for b in ("pool_uncertain_2","pool_knn_2","pool_area_2"):
            for ref in counts:
                if ref==b:continue
                c0=summary(counts[ref]);c1=summary(counts[b])
                diff=c0["errors"]-c1["errors"]
                gain_f1=100*(c1["f1"]-c0["f1"])
                info[unit][b+" vs "+ref]=dict(saved=int(diff[0]),error_ci=interval(diff[1:]),
                      f1pp=float(gain_f1[0]),f1pp_ci=interval(gain_f1[1:]),
                      rel_ci=interval((diff/c0["errors"])[1:]))
        for k in ["pool_uncertain_2 vs uncertain_2","pool_knn_2 vs pool_uncertain_2","pool_knn_2 vs fixed_2",
                  "pool_knn_2 vs pool_area_2","pool_uncertain_2 vs fixed_2"]:
            print(unit,k,info[unit][k]["saved"],info[unit][k]["error_ci"])
    save(D/"resampled.json",dict(method="rerank within each resampled batch, validation history held fixed",
            seed=20261223,repeats=5000,source=digest(D/"results.json"),**info))

if __name__=="__main__":resample()
