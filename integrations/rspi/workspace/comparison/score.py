"""Score the sealed workbench experiment. Does not tune or write inference policies."""
from paired import *
from oracle import fixed_oracle
import csv
from collections import Counter

def write_table(path,rows):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def outcomes(base,expert,mask):
    return np.where(mask[...,None],expert,base)

def coverage(split,d,ok):
    reasons=Counter()
    for j in range(len(ok)):
        if not ok[j].all():
            r=load(D/"pairs"/split/f"{j+1:03d}.json")
            reasons.update(row["reason"] for i,row in enumerate(r["cases"]) if not ok[j,i])
    values=d["label_values"].sum(axis=0)
    return dict(total=ok.size,accepted=int(ok.sum()),excluded=int((~ok).sum()),reasons=dict(reasons),
                fallback=int(d["fallback"].sum()),gt_in_excluded=int(d["gt"][~ok].sum()),
                blocked_parents=int((~ok).any(axis=1).sum()),empty=int(((d["gt"]==0)&ok).sum()),
                non_binary_labels={str(i):int(v) for i,v in enumerate(values) if v and i not in (0,255)})

def stats(base,conf,gt,ok,mask):
    delta=errors(base)-errors(conf)
    empty=(gt==0)&ok
    count=lambda x:int(x.sum())
    parent=delta.sum(axis=1)
    return {**metrics(conf),"reviews":count(mask),"saved":int(delta.sum()),
            "parent_gain":count(parent>0),"parent_loss":count(parent<0),"parent_same":count(parent==0),
            "tile_gain":count(delta>0),"tile_loss":count(delta<0),
            "empty_fp_tiles":count((conf[...,1]>0)&empty),"empty_fp":int(conf[...,1][empty].sum()),
            "parents_touched":count(mask.any(axis=1))}

def histories(val,results):
    trials=val["trials"]
    lib=load(D/"library.json")["sizes"]
    out=[]
    for n in HISTORY:
        rng=np.random.default_rng(20261223+n)
        samples=np.stack([rng.choice(len(trials),n,replace=False) for _ in range(1000)])
        value=trials[samples].sum(axis=1)
        policy=value.argmax(axis=1)
        benefits=np.array([results[m+"_2"]["saved"] for m in METHODS])[policy]
        cur=lib[str(n)]
        suffix=("_h"+str(n) if n<64 else "")+"_2"
        out.append(dict(parents=n,review_cost=len(cur["benefit"]),winner=cur["winner"],
                promoted=cur["promoted"],lower=cur["crosscheck"]["lower"],
                counts={m:int((policy==i).sum()) for i,m in enumerate(METHODS)},
                ties=int(((value==value.max(axis=1,keepdims=True)).sum(axis=1)>1).sum()),
                saved_interval=interval(benefits),mean_saved=float(benefits.mean()),
                saved={s:results[s+suffix]["saved"] for s in ("fixed","history","knn","promotion")}))
    return out

def report():
    seal=frozen()
    with np.load(D/"first_pass.npz",allow_pickle=False) as a:x,ok,keys=a["x"],a["ok"],a["keys"]
    with np.load(D/"decisions.npz",allow_pickle=False) as a: masks={k:a[k] for k in a.files}
    val=np.load(D/"validation.npz",allow_pickle=False)
    for j,p in enumerate(load(D/"library.json")["inputs"]):
        check(p==digest(D/"pairs"/"val"/f"{j+1:03d}.json"),"history drift")
    d=evaluate("test",seal["receipts"])
    audit={s:coverage(s,r,valid) for s,r,valid in [("test",d,ok),("val",val,val["ok"])]}
    np.savez(D/"counts.npz",**d)
    base,mean,sn,g=d["base"],d["mean"],d["single"],gain(d)
    gids=coordinates(len(base))
    paired=Paired(gids)
    main,reference=seal["primary"],seal["reference"]
    masks["oracle"],bound=fixed_oracle(ok,g,masks[main],paired)
    check(np.array_equal(masks[main].sum(axis=1),masks[reference].sum(axis=1)),"different review budgets")
    confusion_map={name:outcomes(base,mean,v) for name,v in masks.items()}
    fixed=confusion_map[reference]
    prop=confusion_map[main]
    results={name:stats(base,c,d["gt"],ok,masks[name]) for name,c in confusion_map.items()}
    comparisons={name:paired.compare(c,prop) for name,c in confusion_map.items()
                 if name in {"base","all","fixed_2","uniform_2","area_2","entropy_2","soft_2","edge_2",
                             "oracle","knn_2","history_2","promotion_2"}}
    # Raw single SNUNet and hard replacement are auxiliary comparisons, without M6/M7.
    single=stats(base,sn,d["gt"],ok,ok)
    comparisons["single"]=paired.compare(sn,prop)
    replaced={k:stats(base,outcomes(base,sn,masks[k]),d["gt"],ok,masks[k])
              for k in [reference,main,"area_2","history_2"]}
    # Ratio of expected counts for random selection without replacement.
    fraction=np.minimum(ok.sum(1),2)/np.maximum(1,ok.sum(1))
    random_conf=base+(mean-base)*fraction[:,None,None]
    expected=metrics(random_conf)
    expected.update(reviews=int(masks[main].sum()),saved=results["base"]["errors"]-expected["errors"])
    comparisons["random_expected"]=paired.compare(random_conf,prop)
    against_fixed={k:paired.compare(fixed,c) for k,c in confusion_map.items() if
                   k in {"uncertain_1","uncertain_2","area_2","history_2","knn_2","pool_uncertain_2","pool_area_2"}}
    vs_primary={k:paired.compare(prop,c) for k,c in confusion_map.items() if k in {"history_2","pool_uncertain_2",
             "pool_area_2","pool_soft_2","knn_2","promotion_2","uncertain_1","uncertain_4"}}
    per_image=(errors(fixed)-errors(prop)).sum(axis=1)
    per_group=np.bincount(gids,weights=per_image).astype(int)
    stress={}
    for km in [1,2,3,5,10]:
        classes=coordinates(len(base),km)
        block=np.bincount(classes,weights=per_image).astype(int)
        stress[str(km)]=dict(blocks=len(block),wins=int((block>0).sum()),losses=int((block<0).sum()),
            min_left_out=int(per_image.sum()-block.max()),ci=interval(weights(classes)@per_image))
    complete=ok.all(axis=1)
    exact=np.count_nonzero((masks[main]&masks[reference]).sum(1)==2)
    distinction=dict(same_2=int(exact),both=int((masks[main]&masks[reference]).sum()),
              largest_gain=int(per_image.max()),largest_loss=int(per_image.min()),
              without_best=int(per_image.sum()-per_image.max()),complete=int(complete.sum()),
              complete_advantage=int(per_image[complete].sum()),
              geo_saved=per_group.tolist(),sizes=np.bincount(gids).tolist(),geo_sensitivity=stress)
    rows=[]
    parents=[]
    for j in range(len(ok)):
        slots=lambda name:" ".join(str(i+1) for i in np.where(masks[name][j])[0])
        parents.append(dict(scene=j+1,group=int(gids[j])+1,valid=int(ok[j].sum()),
            fixed=slots(reference),adaptive=slots(main),base_errors=int(errors(base[j]).sum()),
            fixed_errors=int(errors(fixed[j]).sum()),adaptive_errors=int(errors(prop[j]).sum()),
            delta=int(per_image[j]),fp_delta=int((prop[j,:,1]-fixed[j,:,1]).sum()),
            fn_delta=int((prop[j,:,2]-fixed[j,:,2]).sum())))
        for i,r in enumerate(load(D/"pairs"/"test"/f"{j+1:03d}.json")["cases"]):
            row=dict(case=r["case"],parent=j+1,position=i+1,accepted=int(ok[j,i]),reason=r["reason"],
                     gt=int(d["gt"][j,i]),fixed=int(masks[reference][j,i]),adaptive=int(masks[main][j,i]))
            for k,v in zip(METHODS,x[j,i]):row[k]=v if ok[j,i] else ""
            for k,a in [("tiny",base),("mean",mean),("snunet",sn)]:
                for field,v in zip(("TP","FP","FN"),a[j,i]):
                    row[k+"_"+field]=int(v) if ok[j,i] else ""
            rows.append(row)
    write_table(D/"per-tile.csv",rows)
    write_table(D/"per-parent.csv",parents)
    write_table(D/"policies.csv",[dict(policy=k,**r) for k,r in results.items()])
    report=dict(freeze_sha256=digest(D/"freeze.json"),scored_utc=now(),
            coverage=audit,metrics=results,expected=expected,single=single,replace=replaced,
            oracle=bound,main_vs=comparisons,vs_fixed=against_fixed,vs_main=vs_primary,
            history=histories(val,results),sensitivity=distinction,
            counts_sha256=digest(D/"counts.npz"),geo_sha256=digest(D.parents[1]/"review-gain-20261222/data/coords.json"))
    save(D/"results.json",report)
    print("Coverage",audit)
    print("Policy     FP      FN  errors    F1(%)    saved")
    for name in ("base","uniform_2","fixed_2","oracle","area_2","uncertain_1","uncertain_2",
                 "history_2","knn_2","pool_uncertain_2","all"):
        r=results[name]
        print(f"{name:17s} {r['FP']:7d} {r['FN']:7d} {r['errors']:7d} {100*r['f1']:.5f} {r['saved']:8d}")
    print("Against validation fixed",comparisons[reference])
    print("Upper bound",bound)

if __name__=="__main__":report()
