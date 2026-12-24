"""Secondary checks. Do not update the frozen selector, training library or scores."""
from collections import Counter
from rebudget import *
from score import stats,write_table,outcomes
from mcp_services.scene_c.review_policy import select

def geo():
    catalog=load(D.parents[1]/"review-gain-20261222/data/coords.json")
    centers=[]
    for split,size in (("val",64),("test",128)):
        for n in range(1,size+1):
            w,t,e,b=catalog[f"{split}_{n}.png"]
            centers.append((math.radians((w+e)/2),math.radians((t+b)/2)))
    x,y=np.array(centers).T
    half=lambda z:np.sin((z[:,None]-z[None,:])/2)**2
    km=12742*np.arcsin(np.sqrt(half(y)+np.outer(np.cos(y),np.cos(y))*half(x)))
    blocks=np.arange(len(x))
    for i,j in zip(*np.where(km<=3)):blocks[blocks==blocks[i]]=blocks[j]
    return km[64:,:64],(blocks[64:,None]!=blocks[None,:64])

def identities(split):
    rows=[r for f in sorted((D/"pairs"/split).glob("*.json")) for r in load(f)["cases"]]
    return {(r["identity"]["before_sha256"],r["identity"]["after_sha256"]) for r in rows}

def history_check(a,d,masks):
    val=np.load(D/"validation.npz",allow_pickle=False)
    idx=np.array(load(D/"library.json")["sizes"]["64"]["parents"])-1
    x,ok,keys=a["x"],a["ok"],a["keys"]
    v=identities("val")
    t=identities("test")
    flat=lambda s:{p for pair in s for p in pair}
    dist,groups=geo()
    detail=dict(shared_pairs=len(t&v),shared_inputs=len(flat(t)&flat(v)),near_3km=int((dist.min(axis=1)<=3).sum()),
                nearest_km=np.quantile(dist.min(axis=1),[0,.25,.5,.75,1]).tolist(),strategies={})
    vg=gain(val)
    for label,allowed in [("original",dist>=0),("distance_3km",dist>3),("component_3km",groups)]:
        pred=np.zeros_like(ok,float)
        for j in range(len(x)):
            pick=idx[allowed[j,idx]]
            check(len(pick)>=4,"insufficient remaining history")
            valid=val["ok"][pick]
            lib=dict(archive=val["x"][pick][valid],benefit=vg[pick][valid])
            pred[j]=score(x[j:j+1],"knn",lib)[0]
        out=dict(retained=np.quantile(allowed.sum(1),[0,.5,1]).tolist())
        for local in (True,False):
            name="knn_2" if local else "pool_knn_2"
            choice=select(pred,ok,keys,2,pooled=not local)
            if label=="original":check(np.array_equal(choice,masks[name]),"wrong historical reconstruction")
            conf=outcomes(d["base"],d["mean"],choice)
            out[name]=dict(**metrics(conf),saved=int((choice*gain(d)).sum()),
                          changed=int((choice&~masks[name]).sum()))
        detail["strategies"][label]=out
    return detail

def label_sensitivity(d,a,masks):
    # Re-read all published archive labels. Count raw TP,FP,FN from bit operations
    # against a tile-by-tile reference, independent of the original reshape.
    ok=a["ok"]
    base=np.zeros_like(d["base"])
    expert=np.zeros_like(d["mean"])
    base_off=np.zeros_like(base)
    expert_off=np.zeros_like(expert)
    other=Counter()
    with zipfile.ZipFile(CFG["archives"]["test"]["path"]) as z:
        for j in range(128):
            with Image.open(io.BytesIO(z.read("label/test_"+str(j+1)+".png"))) as img:
                label=img.convert("L")
            with np.load(D/"pairs"/"test"/f"{j+1:03d}.npz",allow_pickle=False) as data:
                p,q=data["primary"],data["secondary"]
                m1=p>.5
                m2=(p+q)*.5>.5
            for i in np.flatnonzero(ok[j]):
                x,y=i%4*256,i//4*256
                l=np.asarray(label.crop((x,y,x+256,y+256)))
                uncertain=(l!=0)&(l!=255)
                other.update(int(v) for v in l[uncertain])
                truth=l>=128
                for dest,correction,b in ((base,base_off,m1[i]),(expert,expert_off,m2[i])):
                    dest[j,i]=[np.count_nonzero(b&truth),np.count_nonzero(b&~truth),np.count_nonzero(~b&truth)]
                    # Flip intermediate values to background under the stricter label read.
                    predicted=int(np.count_nonzero(b&uncertain))
                    correction[j,i]=[-predicted,predicted,-int(np.count_nonzero((~b)&uncertain))]
    check(np.array_equal(base,d["base"]) and np.array_equal(expert,d["mean"]),
          "independent pixel counter disagreed")
    contrasts={}
    for label,b,e in [("threshold_128",base,expert),("threshold_255",base+base_off,expert+expert_off)]:
        c0=metrics(outcomes(b,e,masks["fixed_2"]))
        c1=metrics(outcomes(b,e,masks["uncertain_2"]))
        contrasts[label]=dict(saved=c0["errors"]-c1["errors"],f1pp=100*(c1["f1"]-c0["f1"]))
    return dict(intermediate_values=dict(other),contrast=contrasts,verified=int(ok.sum()))

def high_budget(d,a,masks):
    ok=a["ok"]
    base,mean=d["base"],d["mean"]
    rank=sorted_windows(a["x"],ok,a["keys"],None,"uncertain")
    m=masks["pool_uncertain_8"]
    item=outcomes(base,mean,m)
    overall=metrics(item)
    info=dict(metrics=overall,reviews=int(m.sum()),saved_vs_all=int((errors(mean)-errors(item)).sum()),
             equal_tiles=int((~m&ok&np.all(mean==item,axis=2)).sum()),
             better=int((errors(mean)>errors(item)).sum()),worse=int((errors(mean)<errors(item)).sum()))
    for name,w0 in Paired(coordinates(len(ok))).w.items():
        w=np.vstack([np.ones(len(ok),int),w0])
        half=w@base.sum(1)+pooled_delta(w,rank,mean-base,ok,per_parent=8)
        check(np.array_equal(half[0],item.sum(axis=(0,1))),"mismatched high quota")
        full=summary(w@mean.sum(1))
        split=summary(half)
        diff=100*(split["f1"]-full["f1"])
        info[name]=dict(f1pp=diff[0].item(),f1pp_ci=interval(diff[1:]),
               error_ci=interval((full["errors"]-split["errors"])[1:]))
    return info

def main():
    frozen()
    d=np.load(D/"counts.npz",allow_pickle=False)
    a=np.load(D/"first_pass.npz",allow_pickle=False)
    masks=dict(np.load(D/"decisions.npz",allow_pickle=False))
    masks.update(dict(np.load(D/"coverage-decisions.npz",allow_pickle=False)))
    data=load(D/"results.json")
    check(digest(D/"counts.npz")==data["counts_sha256"],"changed counts")
    g=gain(d);b=errors(d["base"])
    obs={}
    for k,m in masks.items():
        obs[k]=dict(reviews=int(m.sum()),error_in_chosen=int(b[m].sum()),error_share=float(b[m].sum()/b.sum()),
                better=int((g[m]>0).sum()),worse=int((g[m]<0).sum()),equal=int((g[m]==0).sum()),
                net=int(g[m].sum()),gross=int(g[m&(g>0)].sum()),damage=int(-g[m&(g<0)].sum()))
    write_table(D/"selection-impact.csv",[dict(plan=k,**v) for k,v in obs.items()])
    r=dict(source=digest(D/"results.json"),identity=history_check(a,d,masks),
           label=label_sensitivity(d,a,masks),high_quota=high_budget(d,a,masks),impact=obs)
    save(D/"sensitivity.json",r)
    for k in ["identity","label","high_quota"]:print(k,r[k])

if __name__=="__main__":
    main()
