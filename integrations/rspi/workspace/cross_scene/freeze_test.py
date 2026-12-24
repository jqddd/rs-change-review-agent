"""Audit cross-domain overlap and commit identities without opening a test label."""
from arms_config import *
from collections import Counter
def freeze():
    ids=[]
    for name in ("vfirst","vegypt"):
        cfg=load(D/f"protocol/{name}.keys.json")
        ids.extend(cfg["labels"].values())
    test=[r for domain in ("levir","whu","valais","egy") for r in protocol(domain,"test")]
    check(len({i["id"] for i in test+ids})==len(test)+len(ids),"duplicate ID")
    check(len(test)==2048 and len(ids)==768,"wrong sample sizes")
    seen=Counter(signature(r) for r in test)
    valpix=Counter(signature(r) for r in ids)
    overlap=set(seen)&set(valpix)
    result=dict(used_validation=len(ids),test=len(test),overlap=len(overlap),repeated_test=len(test)-len(seen),repeated_validation=len(ids)-len(valpix))
    print(result,flush=True)
    check(not overlap,"training and testing pixel identities overlap")
    items=[]
    for r in sorted(test,key=lambda k:qsha([k["id"],"order"])):
        items.append(dict(id=r["id"],hashes={j:r["hashes"][j] for j in ("before","after")}))
    p=D/"protocol/cross.testinputs.json"
    val=dict(items=items,audit=result)
    if p.exists():check(load(p)==val,"different test inputs")
    else:save(p,val)
    print(sha(p))
if __name__=="__main__":freeze()
