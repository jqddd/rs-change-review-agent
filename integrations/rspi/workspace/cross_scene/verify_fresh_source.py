"""Read-only replay of the registered source order and pixel conversions after fresh scoring."""
from confirm_data import D, HERE, RAW, load, save, sha, PINS, SPECS, PROMPTS, records, digest, Image, np
from pairs import code
from collections import Counter
from pathlib import Path
from confirm_math import parse,need
import hashlib,json
def pixels(p):
    with Image.open(p) as img:return np.array(img)
def run():
    require=need
    closed=HERE/"fresh"
    proof=load(closed/"evidence.json")
    require(proof["analysis"]==sha(HERE/"analysis-lock.json") and proof["counts"]==sha(closed/"counts.csv"),"not the closed analysis")
    target=load(D/"protocol/nextagent.answers.json")
    entries=load(D/"protocol/nextagent.entries.json")
    scores=parse(closed)
    index=load(HERE/"gallery.json")
    reg=load(HERE/"sources.json")
    old=load(D/"protocol/mixedlocal.entries.json")
    first={digest(pixels(f)) for e in old.values() for f in e["inputs"].values()}
    require(set(scores)==set(entries)==set(index)==set(target) and len(first)==1186,"support mismatch")
    seen=set(first);dropped=[];found=set()
    cases=Counter();parents=Counter();positive=Counter();no_change=Counter();all_bytes=hashlib.sha256()
    for domain,(task,source,n,side) in SPECS.items():
        split="val" if domain in ("crop","forest","land512") else "test"
        for group in records(domain):
            frames=[digest(v) for r in group for v in r[1:3]]
            if seen.intersection(frames) or len(set(frames))!=len(frames):
                dropped.append(dict(domain=domain,parent=group[0][0].split("#")[0],reason="duplicate frame"))
                continue
            parents[domain]+=1;seen.update(frames)
            for key,before,after,y in group:
                k=code("next-"+domain,split,key)
                require(k not in found,"duplicate ID")
                e=entries[k];r=target[k];m=scores[k]
                require(r["source"]==source and r["task"]==task and r["domain"]==domain==m["domain"] and r["size"]==side,"metadata drift")
                require(r["sample"]==key and m["parent"]==r["parent"]==key.split("#")[0],"parent drift")
                require(e["question"]==PROMPTS[task][cases[domain]%10],"different wording schedule")
                require(index[k]==dict(before=digest(before),after=digest(after),raw_id=key,split=split,source=source),"archive index drift")
                for role,expected in (("before",before),("after",after),("target",y)):
                    f=r["target"] if role=="target" else e["inputs"][role]
                    h=r["target_sha256"] if role=="target" else e["pins"][f]
                    orig=pixels(f)
                    require(sha(f)==h and orig.dtype==expected.dtype and np.array_equal(orig,expected),"changed image "+k+" "+role)
                    all_bytes.update(bytes.fromhex(h))
                actual=int(np.count_nonzero(y))
                require(actual==m["pos"] and all(tp+fn==actual for tp,fp,fn,tn in m["masks"].values()),"positive count mismatch")
                if domain=="semantic":
                    for uid,f in r["semantic"].items():
                        require(sha(f["path"])==f["sha256"],"modified semantic target")
                found.add(k);cases[domain]+=1;positive[domain]+=actual;no_change[domain]+=int(actual==0)
            if cases[domain]>=n:break
        print(source,cases[domain],"verified",flush=True)
    require(cases==reg["sources"] and parents==reg["parents"] and reg["excluded"]==dropped,"source selection")
    require(set(target)==found and len(seen)==3118 and len(dropped)==3,"fresh scope")
    facts=dict(frames=len(seen),photos=len(found)*2,labels=len(found),exclusions=len(dropped),positive=dict(positive),empty=dict(no_change),
        cases=dict(cases),parents=dict(parents),ordered_digest=all_bytes.hexdigest(),counts=proof["counts"],
        analysis=proof["analysis"],source=sha(Path(__file__)),archives={k:v[0]for k,v in PINS.items()})
    output=HERE/"fresh/source-audit.json"
    if output.exists():require(load(output)==facts,"changed audit")
    else:save(output,facts)
    print("Matched raw pairs, reference masks, task assignments and integer count totals",len(found),sum(no_change.values()))
if __name__=="__main__":run()
