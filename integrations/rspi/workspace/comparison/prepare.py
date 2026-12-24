"""Fit histories only on validation scenes. Lock all test decisions before any scoring."""
from evidence import *
from mcp_services.scene_c.review_policy import score,select
import argparse

def ranked(g,ids):
    return np.argsort(-g[ids].sum(axis=0),kind="stable").tolist()

def fit():
    x,ok,keys,pins=first_pass("val")
    data=evaluate("val",pins)
    g=gain(data)
    ids=sorted(range(len(x)),key=lambda j:priority("history/"+str(j+1)))
    trials=np.array([(choose(x,ok,keys,m,2)*g).sum(axis=1) for m in METHODS]).T
    check(len(ids)==64,"wrong validation size")
    sizes={}
    for size in HISTORY:
        sample=ids[:size]
        current=trials[sample].sum(axis=0)
        first,second=sample[:size//2],sample[size//2:]
        candidate=int(trials[first].sum(axis=0).argmax())
        ref=choose(x,ok,keys,"fixed",2,dict(slots=ranked(g,first)))
        improvement=trials[second,candidate]-(ref*g).sum(axis=1)[second]
        rng=np.random.default_rng(1223+size)
        lower=float(np.quantile(rng.choice(improvement,(5000,len(second))).sum(axis=1),.05))
        sizes[str(size)]=dict(
            parents=[j+1 for j in sample],slots=ranked(g,sample),
            winner=METHODS[int(current.argmax())],candidates={m:int(s) for m,s in zip(METHODS,current)},
            promoted=METHODS[candidate] if lower>0 else "fixed",
            crosscheck=dict(candidate=METHODS[candidate],delta=int(improvement.sum()),lower=lower,
                 reference=ranked(g,first)[:2],wins=int((improvement>0).sum()),n=len(second)),
            archive=x[sample][ok[sample]].tolist(),benefit=g[sample][ok[sample]].tolist())
    library=dict(dataset="LEVIR-CD val",archive_sha256=CFG["archives"]["val"]["sha256"],
        inputs=pins,fields=METHODS,config=PIN,sizes=sizes)
    if (D/"library.json").exists():
        check(load(D/"library.json")==json.loads(json.dumps(library)),"refusing to overwrite a different history")
    else:save(D/"library.json",library)
    np.savez(D/"validation.npz",x=x,ok=ok,trials=trials,**data)
    print("history",digest(D/"library.json"),int(ok.sum()),"windows")
    for size,lib in sizes.items():
        print(size,lib["slots"][:2],lib["winner"],lib["promoted"],lib["candidates"],lib["crosscheck"]["lower"])

def decide(x,ok,keys,library):
    decisions={"base":np.zeros_like(ok),"all":ok}
    for method in ("uniform","fixed",*METHODS,"history","knn","promotion"):
        sizes=HISTORY if method in {"fixed","history","knn","promotion"} else [64]
        for size in sizes:
            pred=score(x,method,library["sizes"][str(size)])
            for k in ([1,2,4,8] if size==64 else [2]):
                name=method+(f"_h{size}" if size<64 else "")+f"_{k}"
                decisions[name]=select(pred,ok,keys,k)
                if size==64 and method in (*METHODS,"history","knn","promotion"):
                    decisions[f"pool_{name}"]=select(pred,ok,keys,k,pooled=True)
    return decisions

def freeze():
    if (D/"freeze.json").exists():
        old=frozen()
        x,ok,keys,pins=first_pass("test")
        check(pins==old["receipts"],"receipt drift")
        choices=decide(x,ok,keys,load(D/"library.json"))
        with np.load(D/"decisions.npz",allow_pickle=False) as existing:
            check(set(existing.files)==set(choices) and all(np.array_equal(existing[k],v) for k,v in choices.items()),
                  "selection drift")
        print("Existing decisions verified",old["utc"],digest(D/"freeze.json"))
        return
    library=load(D/"library.json")
    check(library["config"]==PIN and library["dataset"]=="LEVIR-CD val","history mismatch")
    x,ok,keys,pins=first_pass("test")
    decisions=decide(x,ok,keys,library)
    np.savez(D/"decisions.npz",**decisions)
    np.savez(D/"first_pass.npz",x=x,ok=ok,keys=np.array(keys))
    locked=["study.json","library.json","PROTOCOL.md","DESIGN.md","decisions.npz","first_pass.npz",
            "prepare.py","evidence.py","../source/mcp_services/scene_c/review_policy.py"]
    seal=dict(utc=now(),files={name:digest(D/name) for name in locked},receipts=pins,
        manifest={name:int(m.sum()) for name,m in decisions.items()},
        accepted=int(ok.sum()),N=len(x),primary="uncertain_2",reference="fixed_2")
    save(D/"freeze.json",seal)
    print("Frozen",seal["utc"],len(decisions),"policies",seal["accepted"],"eligible",digest(D/"freeze.json"))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","freeze"])
    args=p.parse_args()
    (fit if args.stage=="fit" else freeze)()
