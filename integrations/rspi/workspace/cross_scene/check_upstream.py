"""Read only the original Git blobs. No checkout, LLM, or inference."""
import collections, hashlib, json, subprocess, sys
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent/"source"
OLD="2649ceb3e8ed46b47ae85613f4a858a22b31dc28"
WORKBENCH="abe86ee746a1716b2ca20590ff0c91e9a8055063"
REPORT="reports/building-external-20261208/frozen-v1/"
def git(*cmd):
    return subprocess.check_output(["git","-C",str(S),*cmd])
def require(ok,msg):
    if not ok:raise ValueError(msg)
def f1(values):
    tp,fp,fn=[sum(r[k] for r in values) for k in ("tp","fp","fn")]
    require(tp+fn>0,"No positive truth")
    return 2*tp/(2*tp+fp+fn)
def keyed(rows):
    z=collections.defaultdict(dict)
    for r in rows:
        k=r["dataset_id"],r["id"]
        require(r["strategy"] not in z[k],"duplicated policy")
        z[k][r["strategy"]]=r
    return z
def run():
    hashes={}
    def doc(s):
        b=git("show",OLD+":"+s)
        hashes[s]=hashlib.sha256(b).hexdigest()
        return json.loads(b)
    require(git("rev-list","--left-right","--count",OLD+"..."+WORKBENCH).split()==[b"0",b"7"],"branch graph")
    require(not git("diff","--name-only",OLD,WORKBENCH,"--","algorithms","scripts/run_mcp_agent.py","agent_framework/tool_selection.py"),"changed algorithms or baseline")
    require(not git("diff","--name-only",OLD+"^",OLD,"--","reports","deliverables"),"new experimental results at HEAD")
    stage1=keyed(doc("reports/building-selection-20261207/seven-candidates-v1/policy_rows.json"))
    require(len(stage1)==176,"unexpected development size")
    first={}
    for d,n in (("levir-mci",48),("valaiscd",128)):
        x=[run for k,run in stage1.items() if k[0]==d]
        common=[g for g in x if all(r["accepted"] for r in g.values())]
        require(len(x)==n and all(len(v)==3 for v in x),"unexpected policy")
        first[d]=dict(n=n,common=len(common),by_strategy={s:dict(accepted=sum(g[s]["accepted"] for g in x),
            calls=sum(g[s]["model_calls"] for g in x),common_f1=f1([g[s] for g in common]))for s in sorted(x[0])})
    selection=doc(REPORT+"selection_freeze.json")
    external=keyed(doc(REPORT+"policy_rows.json"))
    require(len(external)==128 and len(selection["global_ranking"])==7,"wrong test size or candidate set")
    same=lambda r,s:all(r.get(k)==s.get(k) for k in ("attempted_primary_tool","attempted_primary_counts","model_calls","accepted"))
    require(all(same(x["llm_agent"],x["reference_rules"])for x in external.values()),"rules disagree")
    ext={}
    for d in ("s2looking","valaiscd"):
        x=[v for k,v in external.items() if k[0]==d]
        require(len(x)==64 and all(len(g)==4 for g in x),"wrong domain")
        shared=[g for g in x if all(r["accepted"] for r in g.values())]
        attempted=[g for g in x if all(r["model_calls"]>0 for r in g.values())]
        require(all(len(set(bool(r["model_calls"])for r in g.values()))==1 for g in x),"gate differences")
        ext[d]=dict(n=len(x),common=len(shared),attempted=len(attempted),by_strategy={})
        for s in sorted(x[0]):
            chosen={g[s]["attempted_primary_tool"] for g in attempted}
            require(len(chosen)==1,"unexpected within-domain variation")
            actual=next(iter(chosen))
            if s in ("reference_rules","llm_agent"):require(actual==selection["per_domain"][d][0],"wrong rank")
            if s=="fixed_development_best":require(actual==selection["global_best"],"wrong global selection")
            ext[d]["by_strategy"][s]=dict(primary=actual,accepted=sum(g[s]["accepted"] for g in x),
              calls=sum(g[s]["model_calls"] for g in x),common_f1=f1([g[s] for g in shared]),
              attempted_f1=f1([g[s]["attempted_primary_counts"] for g in attempted]))
    totals={s:{k:sum(v["by_strategy"][s][k] for v in ext.values()) for k in ("accepted","calls")} for s in sorted(x[0])}
    facts=dict(source=OLD,workbench=WORKBENCH,hashes=hashes,development=first,external=ext,external_totals=totals,
               same_first_results=len(external),referred_without_changes=sum(not r["llm_agent"]["accepted"] and not r["llm_agent"]["label_positive_pixels"] for r in external.values()))
    out=D/"metrics/upstream.json"
    if "--record" in sys.argv:
        if not out.exists():out.write_text(json.dumps(facts,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    if out.exists():require(json.loads(out.read_text())==facts,"results differ from stored verification")
    print(len(stage1)*3,len(external)*4,totals,"unchanged cases in referrals",facts["referred_without_changes"])
    for d,stats in ext.items():print(d,stats["attempted"],stats["common"],{m:round(v["attempted_f1"],6) for m,v in stats["by_strategy"].items()})
if __name__=="__main__":run()
