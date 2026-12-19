"""Preregister paired analysis, validate new masks and prepare an anonymous queue."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256

from agent_framework.m3_post_review import MODEL,QUESTION,SYSTEM,payload
from algorithms.registration.m3_post_evidence import post_evidence
from .post_m3_candidates import (WORK,ROOT,WEIGHT,COUNT,SOURCE_LOCK,input_pairs,source,
                                 verified_masks,load,write,digest,hash_of)

FROZEN=WORK/"frozen"
SPEC=dict(model=MODEL,request_limit=COUNT,question=QUESTION,
          task="M3 private T01 review after detection. No treatment change to model selection.",
          first_step="Same native TinyCD-LEVIR on all public pairs; repeat mirrored, map mask back.",
          population="Previously selected 72 real RGB pairs plus 18 separate parent windows x 6 conditions.",
          target=dict(intact="keep",mild="keep",large="repair",local="review",mixed="review",swap="reject"),
          criteria=dict(intact_mild_min_kept_fraction=.8,large_swap_max_kept=0,
                        local_mixed_max_kept_fraction=.10,useful_positive_min_f1=.8),
          primary=["paired correct direct acceptance on controlled cases",
                   "paired false acceptance on local/mixed cases",
                   "retention of real positive windows reaching the frozen F1 cutoff"],
          comparison="Same LLM study, previously detect vs now keep; report raw decisions, no policy baselines.",
          interpretation="Only keep selects an internal candidate. Review, reject and repair do not count. "
                         "No official delivery. No real geometric GT. Single prompt per pair. "
                         "Both the post-detection measurements and instructions changed. "
                         "Not an independent test of generalization. No post-hoc adjustment of raw choices.")


def pins():
    files=["agent_framework/m3_post_review.py","algorithms/registration/m3_post_evidence.py",
           "algorithms/registration/local_flow.py","algorithms/registration/m3_patch.py",
           "algorithms/registration/m3_screen.py","mcp_services/tinycd/server.py",
           "mcp_services/tinycd/backend.py","algorithms/tinycd/inference.py"]
    files.extend("scripts/m3_eval/post_m3_"+n+".py"for n in ("candidates","freeze","live"))
    return {f:digest(ROOT/f)for f in files}


def evidence(t):
    (i,key,a,b),record,old=t
    masks=verified_masks(i,key,a,b)
    if record!=dict(seq=i,pair=key,direct=sha256(masks[0].tobytes()).hexdigest(),
                    flip=sha256(masks[1].tobytes()).hexdigest()):
        raise ValueError("Changed candidate on disk")
    post,regions=post_evidence(a,b,*masks)
    assert i==old["seq"]
    request=payload(old["features"],post)
    anon=dict(seq=i,geometry=old["features"],post=post,request_sha=hash_of(request))
    return anon,dict(seq=i,locations=regions,pair=key,candidate=record["direct"])


def freeze():
    q=source()
    masks=load(WORK/"masks.json")
    assert masks["source_lock"]==SOURCE_LOCK and masks["weight"]==WEIGHT
    with ThreadPoolExecutor(max_workers=3)as pool:
        rows=list(pool.map(evidence,zip(input_pairs(),masks["items"],q,strict=True)))
    queue,rois=map(list,zip(*rows))
    assert len(rows)==COUNT==len({t["request_sha"]for t in queue})
    lock=dict(original_protocol=SOURCE_LOCK,detector=WEIGHT,masks=hash_of(masks),
              queue=hash_of(queue),regions=hash_of(rois),system=hash_of(SYSTEM),design=SPEC,
              scripts=pins(),utc=datetime.now(timezone.utc).isoformat())
    FROZEN.mkdir(parents=True,exist_ok=False)
    write(FROZEN/"queue.json",queue)
    write(FROZEN/"regions.json",rois)
    write(FROZEN/"protocol.json",lock)
    print("Frozen",len(rows),hash_of(lock))


if __name__=="__main__":
    freeze()
