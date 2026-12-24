"""Offline verification on generated integer matrices, isolated from scored and live runs."""
from pathlib import Path
import csv,json,tempfile,unittest,sys,random,copy,hashlib
import confirm_math as cm
import contribution as cc
from confirm_reader import D,C,readjson,filehash,write_page,TASKS,ROLES,panel,PHASES

def fake(path):
    # Synthetic records for readers only. The sample IDs and labels never enter the project.
    def output(name,rows):
        with open(path/name,"w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    calls=[];quality=[]
    ids={f"demo-{k}-{i}":(k,i) for k in cm.SPLITS for i in range(2)}
    order=sorted(ids,key=lambda k:hashlib.sha256(("monitoring-mixed-workbench-v1/"+k).encode()).hexdigest())
    for n,k in enumerate(order,1):
        domain,i=ids[k];task="T%02d"%(2+cm.PRIORITY.index(cm.SPLITS[domain]))
        side=256 if domain in cm.SMALL else 512
        pos=155
        def matrix(idx):
            tp=42+idx*(4 if i else -3)
            fp=21+idx
            return (tp,fp,pos-tp,side**2-pos-fp)
        methods={m:matrix(j//3 if side==256 else j%3) for j,m in enumerate(cm.BASE)}
        default={"road":6,"land256":0,"land512":0,"semantic":2,"forest":9,"forest480":9,"crop":1}[domain]
        methods["table_bifa"]=methods[cm.BASE[default]]
        methods["table_cf"]=methods[cm.BASE[3 if domain=="land256" else default]]
        methods["strict_vote"]=methods["tie_vote"]=matrix(1)
        for tag in cm.VARIANTS:
            duo=domain=="land256";chosen=cc.CF if tag=="original" else cc.BIFA
            missing=tag=="original" and not i and domain=="crop"
            goal=not missing and not (domain=="semantic" and tag!="agent" and i)
            correct=task if goal else "T15"
            approved=goal and not missing
            choices=" | ".join((cc.BIFA,cc.CF)) if duo else "" if missing else "demo"
            pick=chosen if duo else choices
            if not missing:methods[tag]=methods["table_cf" if tag=="original" else "table_bifa"]
            prompts=("contract,history" if duo else "contract") if tag=="agent" else ""
            calls.append(dict(id=k,arm=tag,task=task,question="演示 <em>文字</em> "+task+" "+str(i),domain=domain,
              mixed_index=n,correct_delivery=approved,automatic=approved and bool(i),binary_available=not missing,
              receipt=hashlib.sha256((tag+k).encode()).hexdigest(),status="completed" if i else "needs_input" if missing else "needs_review",
              correct_task=goal,correct_goal=goal,detected=correct,has_product=not missing,selected=pick,eligible=0 if missing else 2 if duo else 1,
              candidates=choices,prompts=prompts,plan_seconds=.05,rpc_seconds=1.3,planner_calls=1 if tag!="rules" else 0,
              model_calls=0 if missing else 1,source=domain))
        for option in ("bifa","cf"):methods["contract_"+option]=methods["table_"+option]
        for name,(tp,fp,fn,tn) in methods.items():
            quality.append(dict(id=k,domain=domain,parent=k,method=name,tp=tp,fp=fp,fn=fn,tn=tn))
    output("counts.csv",quality);output("requests.csv",calls)
    res=cm.summarize(path,100)
    (path/"results.json").write_text(json.dumps(res))
    codes=[v["task"] for v in calls if v["arm"]=="agent"]
    ev=dict(requests=filehash(path/"requests.csv"),counts=filehash(path/"counts.csv"),web={"test":{"task":"DEMO"}},
        shuffle_switches=sum(a!=b for a,b in zip(codes,codes[1:])))
    (path/"evidence.json").write_text(json.dumps(ev))
    f=cc.calculate(path,"fresh")
    return dict(result=res,evidence=ev,explain=f)
def fixture(folder):
    doc=fake(folder)
    question=dict(q="核验 <i>文字</i>。",n=2,**{tag:dict(hit=1,auto=0,tools={"tool":1}) for tag in ROLES})
    parts={}
    for k in PHASES:
        z=copy.deepcopy(doc)
        if k=="development":
            z["explain"]["sensors"]={arm:{d:dict(scored=1,n=2,f1=.51) for d in ("urban","burn","slide","flood")} for arm in ROLES}
            z["result"]["keywords"]=dict(undefined=["road"],n=2)
        parts[k]=panel(k,z,[dict(question,task=t) for t in sorted(doc["result"]["delivery"]["agent"]["tasks"])])
    write_page(dict(panels=parts,tasks=TASKS,methods=ROLES),folder/"output.html")
    return doc
class Paired(unittest.TestCase):
    def test_references(self):
        p=cc.past(D/"metrics/monitoring/a16768da247d3fb1",C/"history.json")
        self.assertEqual(p["positive"],12)
        self.assertGreater(p["smallest"],0)
    def test_conservation(self):
        with tempfile.TemporaryDirectory() as path:
            q=Path(path)
            z=fixture(q);e=z["explain"];m=e["components"]
            self.assertEqual(e["profiles"]["agent"]["history"],2)
            self.assertEqual(m["n"],13)
            self.assertAlmostEqual(sum(m["deltas"].values()),z["result"]["matched"]["versus"]["original"])
            self.assertEqual(e["paired"]["original"]["correct_delivery"]["gain"],2)
            self.assertEqual(e["paired"]["original"]["automatic"]["gain"],1)
            self.assertEqual(e["profiles"]["original"]["off_goal"],1)
            self.assertEqual(e["profiles"]["original"]["missing"],1)
            self.assertNotIn("<i>文字</i>",(q/"output.html").read_text())
            (q/"requests.csv").write_text("truncated")
            with self.assertRaisesRegex(ValueError,"input digest"):cc.calculate(q,"fresh")
    def test_both_computations(self):
        with tempfile.TemporaryDirectory() as path:
            q=Path(path)
            z=fake(q)
            from verify_followup import independently_check
            independently_check(q,z["result"],100)
            z["result"]["primary"]["checks"][0]["gap"]-=.01
            with self.assertRaisesRegex(ValueError,"disagrees"):independently_check(q,z["result"],100)
    def test_question_level(self):
        data={"agent":{},"rules":{}}
        for i in range(51):
            for arm in data:
                data[arm][i]=dict(question="A" if i<50 else "B",task="T05",correct_delivery=str((i<50)==(arm=="agent")))
        r=cc.compare(data,"rules","correct_delivery")
        self.assertEqual((r["gain"],r["loss"]),(50,1))
        self.assertEqual(r["phrases"],{"win":1,"loss":1,"tie":0})
if __name__=="__main__":unittest.main()
