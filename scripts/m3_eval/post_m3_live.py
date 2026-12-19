"""Budgeted single-step M3 post-review for this frozen public study. No automatic retries."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import os
from time import perf_counter

from agent_framework.m3_post_review import SYSTEM,payload,decide
from .llm_admission_protocol import WORK as BEFORE, hash_of,load,write,encoded
from .llm_admission_records import LOCK as SOURCE_LOCK

ENDPOINT="https://api.deepseek.com/chat/completions"
FOLDER=BEFORE.parent/"m3-review-first-20261217"
FROZEN=FOLDER/"frozen"
LEDGER=FOLDER/"ledger"
MAX_REQUESTS=180


def validate(expected):
    from .post_m3_freeze import pins,SPEC
    plan=load(FROZEN/"protocol.json")
    if (hash_of(plan)!=expected or plan["design"]!=SPEC or plan["system"]!=hash_of(SYSTEM)
            or plan["original_protocol"]!=SOURCE_LOCK or plan["scripts"]!=pins()
            or plan["masks"]!=hash_of(load(FOLDER/"masks.json"))):
        raise ValueError("Study changed")
    q=load(FROZEN/"queue.json")
    if (hash_of(q)!=plan["queue"] or len(q)!=MAX_REQUESTS
        or len(set(z["request_sha"] for z in q))!=MAX_REQUESTS):
        raise ValueError("Incorrect number of unique inputs")
    for i,z in enumerate(q,1):
        if (set(z)!={"seq","geometry","post","request_sha"} or z["seq"]!=i
                or hash_of(payload(z["geometry"],z["post"]))!=z["request_sha"]):
            raise ValueError("Unapproved fields or invalid binding")
    return q


def claim(i):
    if type(i)is not int or not 1<=i<=180:
        raise ValueError("Invalid request")
    return LEDGER/f"{i:03d}.claim"


def request(client,item):
    i=item["seq"]
    p=payload(item["geometry"],item["post"])
    if hash_of(p)!=item["request_sha"]:
        raise ValueError("Candidate changed")
    record=dict(seq=i,utc=datetime.now(timezone.utc).isoformat(),request_sha=item["request_sha"])
    # Use exclusive creation before every send. Never resend on exceptions or restart.
    write(claim(i),record)
    record.update(status="transport_error",http=None)
    started=perf_counter()
    try:
        result=client.post(ENDPOINT,content=encoded(p))
        record.update(http=result.status_code,status="http_error")
        if result.status_code==200:
            record["status"]="invalid_response"
            answer=result.json()
            c=answer["choices"][0]
            if c["finish_reason"]!="stop":
                raise ValueError("Incomplete response")
            v=decide(c["message"]["content"])
            usage={k:value for k,value in answer.get("usage",{}).items()
                   if type(value)is int and k in {"total_tokens","prompt_tokens","completion_tokens"}}
            record.update(status="ok",decision=v,provider_model=answer["model"],response_sha=hash_of(answer),
                          usage=usage)
    except Exception as exc:
        record["error"]=type(exc).__name__
    record["seconds"]=round(perf_counter()-started,5)
    write(claim(i).with_suffix(".json"),record)
    return record


def run(lock):
    q=validate(lock)
    LEDGER.mkdir(exist_ok=True)
    todo=[item for item in q if not claim(item["seq"]).exists()]
    if not todo:
        print("Budget complete. No new provider requests.")
        return
    import httpx
    from agent_framework.credentials import read_saved_key
    key=os.environ.get("DEEPSEEK_API_KEY")or read_saved_key()
    if not key:
        raise RuntimeError("No local credential")
    with httpx.Client(trust_env=False,follow_redirects=False,timeout=45,
                      transport=httpx.HTTPTransport(retries=0,trust_env=False),
                      headers={"Authorization":"Bearer "+key.strip(),
                               "Content-Type":"application/json"})as client:
        with ThreadPoolExecutor(max_workers=3)as pool:
            i=0
            while i<len(todo):
                chunk=todo[i:i+(1 if not i else 3)]
                batch=list(pool.map(lambda z:request(client,z),chunk))
                i+=len(batch)
                print("Requests used",len(list(LEDGER.glob("*.claim"))),[v["http"]for v in batch],
                      dict(Counter(v["status"]for v in batch)),flush=True)
                if (any(v["http"]!=200 for v in batch)or not any(v["status"]=="ok"for v in batch)):
                    raise RuntimeError("Stopped. No retries.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock",required=True)
    parser.add_argument("--execute-authorized-study",action="store_true")
    args=parser.parse_args()
    if args.execute_authorized_study:
        run(args.lock)
    else:
        print("Offline only",len(validate(args.lock)))
