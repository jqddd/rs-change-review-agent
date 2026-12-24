"""Verify actual capped MCP calls, pre-action choices and byte-identical masks."""
from evidence import *
from paired import metrics,Paired,coordinates
from score import stats,write_table
import argparse, re
from collections import Counter,defaultdict

def raw_batches(name):
    check(re.fullmatch("batch-[a-z0-9_-]+",name) is not None,"bad transport name")
    directory=D/"transport"/name
    groups=defaultdict(list)
    for file in sorted((directory/"mcp-calls").glob("*.json")):
        c=load(file)
        parts=Path(c["arguments"]["output_dir"]).relative_to(directory/"job").parts
        check(c["tool"] in TOOLS+REVIEW and c["status"] in ("ok","cancelled"),"unexpected service call")
        action=c["tool"] if c["status"]=="ok" else "cancelled"
        groups[parts[0]].append((int(file.stem),parts[1],action,file.stat().st_mtime_ns))
    return groups

def verify(batch,numbers,*,preflight=False):
    check(re.fullmatch("[0-9a-f]{16}",batch) is not None,"invalid batch")
    output=D/"live"/batch
    pins={}
    raw={}
    used=set()
    summaries=[]
    masks={k:np.zeros((len(numbers),16),bool) for k in ["fixed","uncertain"]}
    ok=np.zeros((len(numbers),16),bool)
    library=load(D/"library.json")["sizes"]["64"]
    if not preflight:
        seal=frozen()
        decisions=np.load(D/"decisions.npz",allow_pickle=False)
        r=load(D/"results.json")
        check(r["freeze_sha256"]==digest(D/"freeze.json") and r["counts_sha256"]==digest(D/"counts.npz"),
              "inconsistent score input")
    for j,n in enumerate(numbers):
        ref,z,h=receipt("test",n)
        if not preflight:check(h==seal["receipts"][n-1],"collection changed")
        with np.load(z,allow_pickle=False) as fields:
            ok[j]=fields["ok"]
            p=fields["primary"]
            fused=fields["final"]
        x=np.zeros((1,16,len(METHODS)))
        for i in np.where(ok[j])[0]:
            x[0,i]=features(p[i])
        keys=[case_id("test",n,i) for i in range(16)]
        for policy in masks:
            path=output/f"{n:03d}-{policy}-2.json"
            order=path.with_suffix(".order")
            run,lock=load(path),load(order)
            pins[path.name]=digest(path)
            check(run["config"]==PIN and run["policy"]==policy and run["batch"]==batch and run["number"]==n
                  and run["budget"]==2 and lock["method"]==policy and lock["batch"]==batch and lock["number"]==n
                  and lock["budget"]==2 and run["order_sha256"]==digest(order),"unbound decision")
            check(lock["memory_pin"]==(digest(D/"library.json") if policy=="fixed" else ""),"wrong reference")
            check(np.allclose(x[0],lock["first_pass"],rtol=1e-12,atol=1e-12),"score drift")
            check(lock["eligible"]==np.flatnonzero(ok[j]).tolist(),"eligibility drift")
            selected=choose(x,ok[j:j+1],keys,policy,2,library)[0]
            idx=np.flatnonzero(selected).tolist()
            check(run["selected"]==lock["slots"]==idx and len(idx)==run["reviews"]
                  and int(ok[j].sum())==run["detectors"],"wrong calls, selections or quota")
            if not preflight:check(np.array_equal(selected,decisions[policy+"_2"][n-1]),"selection drift")
            masks[policy][j]=selected
            before=[];after=[]
            check(len(run["cases"])==16,"incomplete batch")
            for i,row in enumerate(run["cases"]):
                old=ref["cases"][i]
                check(row["identity"]==old["identity"]==lock["input_hashes"][i] and
                      row["meta"]==old["meta"] and row["case"]==keys[i] and lock["members"]==row["meta"]["members"],
                      "image or temporal order mismatch")
                validate_calls(row,bool(ok[j,i]),bool(selected[i]))
                before.extend((keys[i],c["tool"]) for c in row["first"])
                after.extend((keys[i],c["tool"]) for c in row.get("second",[]))
                check(row["reason"]==old["reason"],"changed gate")
                if ok[j,i]:
                    check(mask_hash(p[i]>.5)==row["primary"]["mask_sha256"]==old["primary"]["mask_sha256"],
                          "primary mismatch")
                if selected[i]:
                    check(row.get("fallback")==old.get("fallback"),"different fallback")
                    zkey="primary" if row.get("fallback") else "secondary"
                    check(mask_hash(fused[i])==row[zkey]["mask_sha256"]==old[zkey]["mask_sha256"],
                          "changed second-pass mask")
                else:check("secondary" not in row,"unselected expert output")
            t=run["transport"]
            if t not in raw:raw[t]=raw_batches(t)
            stamp=order.stat().st_mtime_ns
            names=[k for k,a in raw[t].items() if k.startswith(f"live_{n}_") and
                   [(case,tool) for _,case,tool,_ in a]==before+after and (t,k) not in used]
            exact=[k for k in names if raw[t][k][len(before)-1][3]<=stamp
                   and (not after or raw[t][k][len(before)][3]>=stamp)]
            check(len(exact)==1,"unable to match pre-action order with original sequential MCP transport "+path.name)
            group=exact[0]
            used.add((t,group))
            seq=raw[t][group]
            check(seq[-1][0]-seq[0][0]+1==len(seq),"interleaved calls")
            summaries.append(dict(number=n,method=policy,slots=" ".join(str(i+1) for i in idx),
                      detectors=run["detectors"],reviews=run["reviews"],raw_calls=len(seq),
                      step_a_ms=run["primary_ms"],total_ms=run["total_ms"],transport=t,
                      group=group,first_call=seq[0][0],last_call=seq[-1][0],order_sha256=run["order_sha256"]))
    print("Verified",len(numbers),"pairs x 2 policies,",sum(a["raw_calls"] for a in summaries),
          "raw MCP calls.",flush=True)
    if preflight:return
    data=np.load(D/"counts.npz",allow_pickle=False)
    idx=np.asarray(numbers)-1
    a,m,gt=(data[k][idx] for k in ["base","mean","gt"])
    compared={k:np.where(v[...,None],m,a) for k,v in masks.items()}
    overall={}
    for k in masks:
        group=[s for s in summaries if s["method"]==k]
        durations=np.array([s["total_ms"] for s in group])/1000
        d=stats(a,compared[k],gt,ok,masks[k])
        if len(numbers)==128:check(d==r["metrics"][k+"_2"],"aggregate drift")
        overall[k]=dict(metrics=d,primary=sum(s["detectors"] for s in group),secondary=sum(s["reviews"] for s in group),
                 mcp_calls=sum(s["raw_calls"] for s in group),seconds=float(durations.sum()),
                 median_s=float(np.median(durations)),p90_s=float(np.quantile(durations,.9)))
    gids=np.unique(coordinates(128)[idx],return_inverse=True)[1]
    delta=Paired(gids).compare(compared["fixed"],compared["uncertain"])
    all_raw=sum(len(v) for groups in raw.values() for v in groups.values())
    matched=sum(s["raw_calls"] for s in summaries)
    info=dict(utc=now(),batch=batch,parents=numbers,total=int(ok.size),eligible=int(ok.sum()),
              baseline=metrics(a),policies=overall,difference=delta,inputs=pins,
              results_sha256=digest(D/"results.json"),freeze_sha256=digest(D/"freeze.json"),
              mcp_total=matched,other_calls_in_transports=all_raw-matched,mask_mismatches=0,choice_mismatches=0,
              cancelled=[dict(batch=t,run=k,entries=len(items)) for t,groups in raw.items()
                    for k,items in groups.items() if any(x[2]=="cancelled" for x in items)])
    write_table(output/"timings.csv",summaries)
    save(output/"audit.json",info)
    print("Verified raw report masks and quota against frozen predictions. Totals",overall)
    return info

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("batch")
    p.add_argument("count",type=int,choices=range(1,129),metavar="1..128")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    verify(a.batch,list(range(1,a.count+1)),preflight=a.preflight)
