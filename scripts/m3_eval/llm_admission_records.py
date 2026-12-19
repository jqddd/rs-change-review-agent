"""Seal blind model choices before reading the hidden geometry conditions or label scores."""
from __future__ import annotations
from .llm_admission_protocol import (WORK,LIMIT,GUIDE,hash_of,write,load,body,encoded,decision,SYSTEM)
from collections import Counter

LEDGER=WORK/"ledger"
FROZEN=WORK/"frozen"
SEAL=WORK/"decisions.json"
LOCK="8edbca3bae02cef834e3add9bd9779fb9644716fa5a6aa5a6dabf9934b911a07"


def seal_decisions():
    lock=load(FROZEN/"protocol.json")
    q=load(FROZEN/"queue.json")
    if (hash_of(lock)!=LOCK or hash_of(q)!=lock["queue"] or lock["design"]!=GUIDE
            or lock["system"]!=hash_of(SYSTEM) or len(q)!=LIMIT):
        raise ValueError("Unlocked experiment")
    if any(len(list(LEDGER.glob(ext)))!=LIMIT for ext in ("*.json","*.claim")):
        raise ValueError("Incomplete response ledger")
    records=[]
    for i,req in enumerate(q,1):
        f=LEDGER/f"{i:03d}.json"
        claim=load(f.with_suffix(".claim"))
        r=load(f)
        if (not r["seq"]==i==req["seq"] or claim!={k:r[k]for k in ("seq","request_sha","utc")}
            or not req["request_sha"]==r["request_sha"]==hash_of(body(req["features"]))):
            raise ValueError("Incorrect response binding")
        if r["status"]=="ok":
            if r["http"]!=200 or r["decision"]!=decision(encoded(r["decision"])):
                raise ValueError("Invalid result")
        records.append(r)
    sealed=dict(study=LOCK,records=records,choices=hash_of(records))
    if SEAL.exists():
        if load(SEAL)!=sealed:
            raise ValueError("Changed decisions")
    else:
        write(SEAL,sealed)
    return sealed


def results():
    sealed=seal_decisions()
    key=load(FROZEN/"answer_key.json")
    meta=load(FROZEN/"protocol.json")
    if hash_of(key)!=meta["key"]:
        raise ValueError("Changed inputs")
    rows=[]
    for r,k in zip(sealed["records"],key,strict=True):
        if r["seq"]!=k["seq"]:
            raise ValueError("Changed order")
        rows.append(dict(**k,**r.get("decision",dict(action="missing",reason="technical",confidence=None)),
                         seconds=r["seconds"],status=r["status"]))
    return rows


if __name__=="__main__":
    s=seal_decisions()
    print("Locked",s["choices"],Counter(r["provider_model"]for r in s["records"]))
    rows=results()
    for c in ["natural",*GUIDE["controlled_target"]]:
        print(c,dict(Counter(r["action"]for r in rows if r["condition"]==c)))
    for c in ["levir","whu","s2looking"]:
        print(c,dict(Counter(r["action"]for r in rows if r["condition"]=="natural"and r["domain"]==c)))
