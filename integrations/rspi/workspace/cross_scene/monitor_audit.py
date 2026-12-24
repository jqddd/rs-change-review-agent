"""Audit the RSPi transport, original task selector, outputs, tool inputs and weights before scoring."""
from setup_tools import *
from report import check,pinned,readmask,conf,score,csvout,pct,TASKS
from mcp_services.cross_scene.tasks import BIFA,CF,DS,CROP,SEG,ROAD,TREES,COMPETITORS,GENERIC,mixed_key,validate,field_names
from mcp_services.cross_scene.selector import bound_registry
from agent_framework.adaptive import permitted,steps,OUTPUTS,SELECT,SPECIAL
import numpy as np
from collections import Counter,defaultdict
import re,time
NAMES={BIFA:"BiFA-SYSU",CF:"ChangeFormer-DSIFN",ROAD:"MCI-Road",TREES:"ForestChat",DS:"BiFA-DSIFN",SEG:"MambaSCD-SECOND",CROP:"BiFA-CLCD"}
STAGES=(SELECT,"rs_analyze_image_pair")
def checkfile(path,h,folder):
    p=Path(path).resolve(strict=True)
    check(p.is_relative_to(folder) and p==Path(path),"path outside job")
    return pinned(p,h)
def approved_weights():
    approved=defaultdict(set)
    for row in bound_registry()["models"].values():
        for tool in row.get("tool_ids",[]):
            for f in row.get('checkpoint_files',[]):
                if tool in GENERIC:pinned(Path(f['path']),f['sha256'])
                approved[tool].add(f["sha256"])
    check(all(len(approved[t])==1 for t in GENERIC),"fixed model pin missing")
    return approved
def verify_mask(path):
    a=readmask(path)
    check(a.ndim==2 and np.isin(a,[0,1,255]).all(),"wrong mask encoding")
    return a
def detector(folder,entry,r,expected,approved):
    name=r["tool"]
    check(name not in STAGES and r["ok"],"detector failed")
    args=r["arguments"]
    check(Path(args["output_dir"]).resolve().is_relative_to(folder),"foreign output")
    if "before" in entry["inputs"]:
        check(all(args["image_"+x]==entry["inputs"][x] for x in ("before","after")),"input mismatch")
    else:check(args["analysis_manifest"]==entry["inputs"]["manifest"],"manifest drift")
    recorded={p["path"]:p["sha256"] for p in r["verified_artifacts"]}
    for path,h in recorded.items():checkfile(path,h,folder)
    result=r["result"];kinds={p["kind"]:p["path"] for p in result["artifacts"]}
    check(set(kinds.values())<=set(recorded) and set(expected)<=set(kinds),"missing outputs")
    check(all(expected[k]==kinds[k] for k in expected),"substituted output")
    run=load(Path(kinds["run_record"]))
    prov=result["provenance"]
    if name in GENERIC:
        check(run==result and prov["weight_sha256"] in approved[name],"weight or receipt mismatch")
        check(all(prov["inputs"]["image_"+r]==entry["inputs"][r] for r in ("before","after")),"unexpected model input")
        check(prov["device"]=="cpu","unexpected model device")
        mask=verify_mask(kinds["mask_label"])
        check(not np.any(mask==255) and int(mask.sum())==result["diagnostics"]["changed_pixels"],"invalid native binary output")
    else:
        check(run.get("run_id")==result.get("run_id") and run.get("provenance")==prov,"lost provenance")
        hashes=set(re.findall(r"[a-f0-9]{64}",json.dumps(prov)))
        if approved[name]:check(hashes & approved[name],"unknown model weight "+name)
    return kinds

class Archive:
    def __init__(self,batch,approved=None,current=True):
        check(re.fullmatch("[a-f0-9]{16}",batch),"invalid batch")
        self.approved=approved or approved_weights()
        self.batch=batch;self.base=D/"panels"/batch
        transport=load(self.base/"transport.json")
        receipt=transport["receipt"]
        check(transport["tool"]=="run_monitoring_panel" and transport["server"]=="rs_cross_scene_workbench" and receipt["batch"]==batch,"wrong client")
        ledger=load(pinned(D/"release/ledger"/(transport['release']+".json"),transport['release']))
        self.release=transport['release']
        closed=load(pinned(self.base/"closed.json",receipt["sha256"]))
        name=closed["name"];self.name=name
        check(closed["batch"]==batch and receipt["name"]==name and ledger["monitoring"][name]==receipt["seal"]==closed["seal"],"unregistered MCP experiment")
        cfg=load(pinned(D/f"protocol/{name}.job.json",closed["seal"]))
        if current:
            for path,h in cfg['code'].items():pinned(Path(path),h)
        self.cfg=cfg;self.closed=closed
        self.mode=cfg["mode"];self.catalog=load(pinned(D/f"protocol/{name}.entries.json",cfg["entries"]))
        self.fixed=cfg.get("fixed",True)
        self.order=sorted(self.catalog,key=mixed_key)
        self.live=load(pinned(self.base/"live.json",closed["live_sha256"]))
        check(self.live["order"]==self.order==cfg["order"] and set(closed["receipts"])==set(self.order),"sequence mismatch")
        check(len(self.order)==cfg["count"]==receipt["count"] and closed["mode"]==self.mode,"count or mode")
        if self.mode=="local":
            check(closed["planner"]==self.live["planner"] and closed["planner"]["goal_calls"]==len(self.order)
                  and not closed["planner"]["cache_hits"],"missing independent intent calls")
        self.totals=Counter();self.actual=Counter();self.detectors=Counter();self.fixed_counts=Counter()
        self.status=Counter();self.rows={};self.interpretations=Counter()
    def audit_one(self,k):
        entry=self.catalog[k];validate(entry)
        p=self.base
        row=load(pinned(p/f"records/{k}.json",self.closed["receipts"][k]))
        r=load(pinned(p/f"decisions/{k}.json",self.live["receipts"][k]))
        check(row["id"]==k and row["live"]==r,"altered live decision")
        folder=p/"live"/k
        for file,h in r["files"].items():checkfile(folder/file,h,folder)
        trace=load(folder/"adaptive_result.json")
        check(trace['question']==entry["question"] and trace['status']==r["status"] and r["intent"]==trace.get("intent") and trace["deliveries"]==r["deliveries"],"altered route")
        prompts=load(folder/"planner.json")
        check(prompts and prompts[0]["data"]==dict(question=entry['question'],inputs=field_names(entry["inputs"])),"goal was not blind")
        check(all(m['mode']==("rules" if self.mode=="rules" else "qwen-local") for m in prompts),"planner substitution")
        for m in prompts[1:]:
            data=m["data"]
            check(set(data)=={"task","requirement","candidates","priority","features","previous_failed"},"unexpected candidate inputs")
            check(not any(v.get('reference') for v in data['candidates'].values()),"held-out score leak")
            check("/Users/" not in json.dumps(data) and k not in json.dumps(data),"identity leak")
        calls=load(folder/'invocations.json')
        check([x["tool"] for x in calls]==[x["tool"] for x in r["calls"]],"call sequence")
        for path,h in r["artifacts"].items():checkfile(path,h,folder)
        intent=r["intent"] or {}
        self.status[r["status"]]+=1
        self.interpretations[intent.get("task","unknown")]+=1
        self.totals.update(dict(questions=1,planner=len(prompts),candidate_calls=len(prompts)-1,rpc=len(calls),files=len(r["artifacts"])))
        for call in calls:
            name=call["tool"];self.actual[name]+=1
            check(not any(w in name for w in ("alignment","registration")),"unexpected spatial alignment")
            if name==SELECT and call["ok"]:
                a=call["arguments"];d=call["result"]["diagnostics"]
                check(a["task_id"]==intent["task"] and not a["dataset_id"] and not d["alignment_check_performed"] and not d['geometry_verified'],"unapproved selector context")
                check(not any(v.get("evaluations") or v.get("reference_evidence") for v in d["candidates"]),"reference leakage")
                for file in d['input_evidence']:check(entry["pins"].get(file["path"])==file["sha256"],"input not independently pinned")
            if name not in STAGES:self.detectors[name]+=1
        if r["deliveries"]:
            check(len(r["deliveries"])==1,"unexpected multistep outcome in scoring panel")
            dd=r["deliveries"][0];tool=dd["tool"]
            check(tool in r["precheck"][0] and permitted(intent,steps(intent)[0],tool),"candidate mismatch")
            inv=next(a for a in calls if a["tool"]==tool and a["ok"])
            artifacts=detector(folder,entry,inv,dd["artifacts"],self.approved)
            required=SPECIAL.get(tool,OUTPUTS.get(intent["task"],{"mask_label"}))
            check(required<=set(artifacts),"incomplete task delivery")
            self.totals["verified"]+=1
        controls=entry["controls"] if self.fixed else []
        check(set(row["controls"])==set(controls),"missing control")
        for name,b in row["controls"].items():
            check(name==b["tool"] and name in GENERIC,"unapproved control")
            wd=p/"fixed"/name/k
            inv=load(pinned(wd/"invocations.json",b["receipt"]))
            check(len(inv)==1 and inv[0]['tool']==name and inv[0]['ok']==b["ok"],"mismatched control")
            self.fixed_counts[name]+=1
            if b["ok"]:
                detector(wd,entry,inv[0],b["outputs"],self.approved)
                self.totals["fixed_verified"]+=1
        self.rows[k]=row
    def verify(self,verbose=True):
        for i,k in enumerate(self.order,1):
            self.audit_one(k)
            if verbose and i%100==0:print(self.batch,'audited',i,flush=True)
        if self.mode=="local":check(self.totals["candidate_calls"]==self.closed["planner"]["candidate_calls"],"different number of planning steps")
        check(dict(self.status)==self.closed["status"],"status mismatch")
        check(self.totals["fixed_verified"]==self.closed["controls"].get("ok",0) and sum(self.fixed_counts.values())==sum(self.closed["controls"].values()),"control mismatch")
        return self
    def evidence(self):
        return dict(batch=self.batch,job=self.name,release=self.release,mode=self.mode,pin=self.closed["seal"],receipt=sha(self.base/"closed.json"),
             key=self.cfg["evidence_key"],input=self.cfg["entries"],order_sha256=hashlib.sha256("\n".join(self.order).encode()).hexdigest(),
             totals=dict(self.totals),primary=dict(self.detectors),fixed=dict(self.fixed_counts),actual=dict(self.actual),
             status=dict(self.status),task=dict(self.interpretations),seconds=self.closed['seconds'],live_seconds=self.live["elapsed"])
    def answers(self):
        check(len(self.rows)==len(self.order),"outputs not checked")
        return load(pinned(D/f"protocol/{self.name}.answers.json",self.cfg["evidence_key"]))
def live(row):
    ds=row["live"]["deliveries"]
    if ds:return ds[0]["tool"],ds[0]["artifacts"]
    return None,{}
if __name__=="__main__":
    for b in sys.argv[1:]:
        arc=Archive(b,current=b!="1b01d6aec177fbb9").verify()
        print(b,arc.evidence()['totals'])
        save(D/"metrics"/"receipts"/(b+".json"),arc.evidence())
