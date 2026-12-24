"""Prepare the finite public input vocabulary from the already sealed study. No reference labels."""
from setup_tools import D, sha, save, load
from agent_framework.adaptive import plan_goal
from mcp_services.cross_scene.tasks import check,pinned,validate,field_names,BIFA,CF
from mcp_services.cross_scene.followup import GUIDE,context
import json
BASE=D/"deepseek"
PLANS={"dsprobe":"nextprobe","dsfresh":"nextagent","dsmix":"nextmix","dsbase":"nextagent"}
CHOOSE="从合法候选中选一个工具。只输出JSON对象，字段tool和reason。无精度证据不得宣称最优。"
class Record:
    def chat(self,messages):
        self.base=messages[0]["content"]
        return "{}"
def prepare():
    lock=load(pinned(D/"confirmation/analysis-lock.json","d2f9b77de285866a3d7a72c42d10dce7fe412f7b68663fbcd57cda672d88d281"))
    release=load(pinned(D/"confirmation/release.json",lock["release"]))
    scores=load(pinned(D/"confirmation/history.json",release["history"]))["f1"]
    rec=Record();plan_goal(rec,"",{})
    prompts={};payloads={};seen=set()
    for tag,name in PLANS.items():
        cfg=load(pinned(D/f"protocol/{name}.job.json",lock["jobs"][name]))
        entries=load(pinned(D/f"protocol/{name}.entries.json",cfg["entries"]))
        ids={}
        for key in cfg["order"]:
            row=entries[key];validate(row)
            data=dict(question=row["question"],inputs=field_names(row["inputs"]))
            text=json.dumps(data,ensure_ascii=False)
            check(not any(q in text for q in ("/",chr(92),"http","@","sk-","Users","token","dataset","password",key)),"not public")
            seen.add(text)
            ids[key]=data
        payloads[tag]=ids
    samples=D/"panels/e11003e7378d52dc"
    close=load(samples/"closed.json")
    catalog=None
    for key in close["receipts"]:
        row=load(pinned(samples/"records"/(key+".json"),close["receipts"][key]))
        messages=load(pinned(samples/"live"/key/"planner.json",row["live"]["files"]["planner.json"]))
        if len(messages)>1:
            body=messages[1]["data"]
            if set(body["candidates"])=={BIFA,CF}:
                catalog=body["candidates"]
                break
    check(catalog and all(not d["reference"] for d in catalog.values()),"catalog changed")
    bonus,kind=context(dict(task="T03",candidates=catalog,priority="balanced"),scores)
    check(kind=="history","different prompt")
    spec=dict(goals=payloads,task=rec.base,guide=GUIDE,choose=CHOOSE,history=bonus,candidates=catalog)
    path=BASE/"public.json"
    if path.exists():check(load(path)==spec,"public vocabulary changed")
    else:save(path,spec)
    print(sha(path),len(seen),{k:len(v)for k,v in payloads.items()},flush=True)
if __name__=="__main__":prepare()
