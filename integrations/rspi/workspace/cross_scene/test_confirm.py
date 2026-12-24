"""Pre-result checks of the follow-up reader, resampling and blinded prompt adapter."""
import unittest,sys,copy,json,hashlib,tempfile,csv
from pathlib import Path
from confirm_math import *
from confirm_questions import PROMPTS
from setup_tools import D,load
from mcp_services.cross_scene.followup import context,GUIDE,Assisted,BIFA,CF
import numpy as np
class Check(unittest.TestCase):
    def test_previous_score(self):
        root=D/"metrics/monitoring/a16768da247d3fb1"
        r=load(root/"metrics.json")
        raw=read(root,"counts.csv")
        with tempfile.TemporaryDirectory() as tmp:
            names=[*raw[0]]
            for x in list(raw):
                if x["method"]=="agent":raw.extend(dict(x,method=y) for y in OTHER)
            def write(values):
                with open(Path(tmp)/"counts.csv","w",newline="",encoding="utf8") as fp:
                    data=csv.DictWriter(fp,fieldnames=names);data.writeheader();data.writerows(values)
            write(raw)
            new=view(parse(tmp),("agent",*FIXED))
            self.assertEqual(new["n"],r["n"])
            for tag,x in r["summary"].items():
                y=new["summary"][tag]
                for a,b in (("macro_f1","macro"),("micro_f1","micro"),("macro_iou","macro_iou"),("f1_256","size256"),("f1_512","size512")):
                    self.assertAlmostEqual(x[a],y[b])
            self.assertAlmostEqual(new["checks"][0]["gap"],r["gap"])
            self.assertEqual(new["checks"][0]["best"],r["primary"])
            write(raw+[raw[-1]])
            with self.assertRaises(ValueError):parse(tmp)
            write([dict(raw[0],fp=-1)]+raw[1:])
            with self.assertRaises(ValueError):parse(tmp)
    def group(self):
        series={}
        for i,d in enumerate(SPLITS):
            n=4 if d=="forest" else 1
            for j in range(n):
                size=256 if d in SMALL else 512
                good=(10,0,0,size*size-10)
                bad=(0,10,10,size*size-20)
                m={t:bad for t in FIXED}
                m["agent"]=bad if d=="forest480" else good
                m["original"]=bad
                series[d+str(j)]=dict(side=size,domain=d,parent=d,pos=10,masks=m)
        return series
    def test_task_weights_not_windows(self):
        s=self.group();res=view(s,("agent",*FIXED),100)
        result=res["summary"]["agent"]
        self.assertAlmostEqual(result["macro"],.9)
        self.assertAlmostEqual(result["size256"],5/6)
        self.assertAlmostEqual(result["source"],6/7)
        self.assertAlmostEqual(result["by_goal"]["森林"],.5)
        self.assertAlmostEqual(result["omit_森林"],1)
        self.assertEqual(res["bootstrap"]["units"]["forest"],1)
        self.assertAlmostEqual(res["bootstrap"]["best"]["low"],.9)
        self.assertAlmostEqual(res["bootstrap"]["best"]["high"],.9)
    def test_missing_never_counts_as_unchanged(self):
        s=self.group();x=s["road0"];x["masks"].pop("agent")
        res=view(s,("agent",*FIXED),100)
        self.assertIn("road",res["undefined"])
        w=view(s,("agent",*FIXED),bound=True)
        self.assertAlmostEqual(w["summary"]["agent"]["macro"],.7)
        self.assertEqual(w["summary"]["agent"]["by_source"]["road"]["fp"],256*256-10)
        self.assertEqual(w["summary"]["agent"]["by_source"]["road"]["fn"],10)
    def test_reselection_each_draw(self):
        s=self.group()
        extra=copy.deepcopy(s["road0"]);extra["parent"]="another"
        s["road1"]=extra
        s["road0"]["masks"]["fixed_01"]=s["road0"]["masks"]["agent"]
        s["road1"]["masks"]["fixed_04"]=s["road1"]["masks"]["agent"]
        out=view(s,("agent",*FIXED),1000)
        ci=out["bootstrap"]
        self.assertLess(ci["best"]["high"],ci["paired"]["fixed_01"]["high"])
    def test_memory_only_when_eligible(self):
        p=load(D/"confirmation/history.json")
        self.assertEqual(len(set(p["ids"])),12)
        opt={BIFA:{},CF:{}}
        base=dict(task="T03",priority="balanced",candidates=opt)
        s,k=context(base,p["f1"])
        self.assertEqual(k,"history")
        self.assertTrue(all(t in s for t in list(opt)+[str(v) for v in p["f1"].values()]))
        for other in [dict(task="T05"),dict(priority="speed"),dict(candidates={BIFA:{}})]:
            self.assertEqual(context({**base,**other},p["f1"]),("","unchanged"))
        for text in [*p["ids"],"SYSU-CD","JL1","SECOND","DSIFN-CD","CLCD","/Users/","LEVIR","T01"]:
            self.assertNotIn(text,s+GUIDE)
        class Echo:
            def chat(self,m):self.msg=m;return "response"
        echo=Echo();llm=Assisted(echo,p["f1"])
        private=dict(question="question",inputs={"provided":["image_before","image_after"]})
        msgs=[dict(role="system",content="std"),dict(role="user",content=json.dumps(private))]
        self.assertEqual(llm.chat(msgs),"response")
        self.assertEqual(msgs[0]["content"],"std")
        self.assertEqual(echo.msg[0]["content"],"std"+GUIDE)
        self.assertEqual(echo.msg[1],msgs[1])
        self.assertEqual(llm.events[0]["type"],"contract")
    def test_prompts(self):
        old=set(r["question"] for r in load(D/"protocol/nextmix.entries.json").values())
        all_prompts={t for group in PROMPTS.values() for t in group}
        self.assertTrue(not old&all_prompts and len(all_prompts)==50)
        self.assertTrue(all(len(group)==10 for group in PROMPTS.values()))
        self.assertTrue(all(not any(a in text for a in ("SYSU","DSIFN","CLCD","SECOND","Mamba","LEVIR","MCI","ForestChat","BiFA","/","T0")) for text in all_prompts))
if __name__=="__main__":unittest.main()
