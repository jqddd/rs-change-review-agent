"""Validate the extra workbench prompts, arithmetic and sample pairing on isolated records."""
from pathlib import Path
import csv,json,tempfile,unittest,hashlib
import numpy as np
from setup_tools import D
from mcp_services.cross_scene.paired import Component,context,GUIDE,ARMS
from mcp_services.cross_scene.tasks import BIFA,CF,mixed_key
from mcp_services.cross_scene.followup import Assisted
from test_contribution import fake
import paired_math as pm
from confirm_reader import SHORT,readjson
from paired_score import EXPERIMENTS
class Echo:
    def __init__(self):self.prompts=[]
    def chat(self,msg):self.prompts.append(msg);return "response"
def synthetic(q):
    raw=fake(q)
    grid=pm.cm.parse(q)
    fields=pm.cm.read(q,"requests.csv")
    data=[]
    for arm in pm.G:
        for src in fields:
            if src["arm"]!=("original" if arm in ("base","memory") else "agent"):continue
            r=dict(src);k=r["id"];ref=grid[k];d=ref["domain"]
            option={"road":6,"land256":0,"land512":0,"semantic":2,"forest":9,"forest480":9,"crop":1}[d]
            if d=="land256" and arm in ("base","guide"):option=3
            m=ref["masks"][pm.cm.BASE[option]]
            selected=next(t for t,j in pm.METHODS.items() if j==option and (ref["side"]==256)==(SHORT[t] in ("MCI-Road","BiFA-SYSU","ChangeFormer-DSIFN","ForestChat")))
            has=r["binary_available"]=="True"
            r.update(arm=arm,side=str(ref["side"]),parent=ref["parent"],order=r["mixed_index"],guide=str(arm in ("guide","both")),
                 memory=str(arm in ("memory","both")and d=="land256"),selected=selected if has else "")
            r.update({f:str(n) if has else "" for f,n in zip(["tp","fp","fn","tn"],m)})
            data.append(r)
    return data
class Check(unittest.TestCase):
    def test_components(self):
        scores=readjson(D/"confirmation/history.json")["f1"]
        targets=[dict(question="demo",inputs={"provided":["image_before","image_after"]}),
               dict(task="T03",candidates={BIFA:{},CF:{}},priority="balanced"),
               dict(task="T03",candidates={BIFA:{},CF:{}},priority="speed"),
               dict(task="T02",candidates={"rs_mci_detect_roads":{}})]
        full=Echo();a=Assisted(full,scores)
        c=Echo();b=Component(c,"guide")
        h=Echo();d=Component(h,"memory",scores)
        for i,obj in enumerate(targets):
            msg=[dict(role="system",content="base"),dict(role="user",content=json.dumps(obj,ensure_ascii=False))]
            for planner in (a,b,d):self.assertEqual(planner.chat(msg),"response")
            self.assertEqual(full.prompts[i],c.prompts[i] if i==0 else h.prompts[i])
            self.assertEqual(msg,h.prompts[i] if i==0 else c.prompts[i])
            self.assertEqual(msg[0]["content"],"base")
            self.assertEqual(full.prompts[i][1],msg[1])
            self.assertEqual(a.events[i],b.events[i] if i==0 else d.events[i])
        self.assertEqual([v["type"]for v in b.events],["contract","unchanged","unchanged","unchanged"])
        self.assertEqual([v["type"]for v in d.events],["unchanged","history","unchanged","unchanged"])
        self.assertRaises(Exception,Component,c,"memory",None)
        self.assertRaises(Exception,Component,c,"guide",scores)
    def test_arms(self):
        self.assertEqual(set(ARMS),{"guideonly","memoryonly","joinedbase","joinedrule"})
        for name in ("nextmix","nextagent"):
            cfg=readjson(D/f"protocol/{name}.job.json")
            self.assertEqual(cfg["order"],sorted(cfg["order"],key=mixed_key))
            self.assertEqual(cfg["count"],1087 if name=="nextmix" else 966)
    def test_effects(self):
        # First effect is the total, then the memory gain without and with guide,
        # the guide gain without and with memory, and finally their interaction.
        self.assertEqual(tuple(pm.contrasts(dict(base=10,guide=14,memory=15,both=21)).values()),(11,5,7,4,6,2))
    def test_summary(self):
        with tempfile.TemporaryDirectory()as tmp:
            q=Path(tmp)
            source=synthetic(q)
            rows,changes=pm.paired_rows(source,"factors")
            result=pm.score(rows,q,500)
            self.assertEqual(result["primary"]["n"],13)
            self.assertEqual(result["bound"]["n"],14)
            self.assertEqual(result["net_delivery"]["both_vs_base"],2)
            self.assertAlmostEqual(result["primary"]["delta"]["interaction"],0)
            self.assertEqual(result["bootstrap"]["effects"]["interaction"]["included"],500)
            self.assertAlmostEqual(result["bootstrap"]["effects"]["interaction"]["high"],0)
            self.assertEqual(result["delivery"]["memory"]["history"],2)
            self.assertEqual(result["matched"]["both_vs_base"]["gain"],2)
            source[0]["fp"]="300" if source[0]["fp"] else "20"
            with self.assertRaises(ValueError):pm.score(rows,q,0)
    def test_wrong_order_and_wrong_message(self):
        with tempfile.TemporaryDirectory()as tmp:
            rows=synthetic(Path(tmp))
            with self.assertRaises(ValueError):pm.paired_rows(rows[1:],"factors")
            rows[0]["guide"]="True"
            with self.assertRaises(ValueError):pm.paired_rows(rows,"factors")
if __name__=="__main__":unittest.main()
