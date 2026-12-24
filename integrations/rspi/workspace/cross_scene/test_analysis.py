"""Contract, guardrail and aggregation checks for offline experiment reports."""
from compare_requests import combine_rows,describe
from extra_publish import add_counts,masked
from diagnostics import trigger,approved_replay
from briefing import TASKS
from report import load
import unittest,csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent

class Checks(unittest.TestCase):
    def test_no_retry_after_attempt_or_output(self):
        approved_replay()
        sample={"question":"给出两期农田变化范围。","inputs":{"before":1,"after":1}}
        r=dict(status="needs_input",reason="no_eligible_tool",intent=dict(task="T06",requirement="crop_transition",operation="detect"),
             calls=[dict(tool="rs_select_change_tools")],deliveries=[])
        self.assertEqual(trigger(r,sample),"paired_extent")
        self.assertIsNone(trigger(dict(r,deliveries=[{}]),sample))
        self.assertIsNone(trigger(dict(r,calls=[dict(tool="rs_bifa_clcd_detect_changes")]),sample))
        self.assertIsNone(trigger(dict(r,status="failed"),sample))
        self.assertIsNone(trigger(dict(r,status="unsupported"),sample))
        self.assertIsNone(trigger(dict(r,reason="clarify_goal"),sample))
        self.assertIsNone(trigger(r,dict(sample,inputs={"manifest":1})))
        self.assertIsNone(trigger(r,dict(sample,inputs={"before":1})))
        for word in ("概率","转入","转出","新增","阈值","动态世界","Dynamic World","减少","置信度","作物类型","方向"):
            self.assertIsNone(trigger(r,dict(sample,question="标记农田变化的"+word)))
        self.assertIsNone(trigger(dict(r,intent=dict(task="T04",requirement="standard",operation="detect")),sample))
    def test_all_and_point_are_distinct(self):
        r=dict(status="needs_review",reason="invalid_operation",intent=dict(task="T18",requirement="standard",operation="detect"),
               calls=[],deliveries=[])
        e=dict(inputs={"manifest":1},question="自动在整幅图提取开放类别候选")
        self.assertEqual(trigger(r,e),"open_automatic")
        for word in ("点击","查询点","指定位置","坐标","这个点"):
            self.assertIsNone(trigger(r,dict(e,question=e["question"]+word)))
        self.assertIsNone(trigger(dict(r,intent=dict(task="T18",requirement="standard",operation="point")),e))
    def test_nine_goals_weighted_results(self):
        def row(i,task,q,yes):
            return dict(id=str(i),task=task,question=q,domain="test",source="test",selected="x",detected=task,
               has_product=True,correct_delivery=str(yes),automatic=yes,correct_task=yes,eligible=1,status="completed",receipt="test")
        x=[row(1,"T02","a",True),row(2,"T02","a",True),row(3,"T02","b",False),row(4,"T05","c",False)]
        y=[row(1,"T02","a",False),row(2,"T02","a",False),row(3,"T02","b",False),row(4,"T05","c",True)]
        z=describe(combine_rows("example",x,y))["correct_delivery"]
        self.assertAlmostEqual(z["agent"]["by_request"],.5)
        self.assertAlmostEqual(z["agent"]["by_task"],1/3)
        self.assertAlmostEqual(z["rules"]["by_request"],.25)
        self.assertAlmostEqual(z["rules"]["by_task"],.5)
        self.assertAlmostEqual(z["rules"]["by_question"],1/3)
        self.assertEqual([z[k] for k in ("only_agent","only_rules","both","neither")],[2,1,0,1])
        with self.assertRaises(ValueError):combine_rows("example",x,y[:-1])
        with self.assertRaises(ValueError):combine_rows("example",x,list(reversed(y)))
    def test_binary_sensors(self):
        a=np.array([[255,0],[1,0]],np.uint8);b=np.array([[1,255],[1,1]],np.uint8)
        self.assertEqual(masked(a,b),dict(tp=1,fp=0,fn=1,tn=0,ignored=2))
        self.assertIsNone(masked(np.full_like(a,255),b))
        self.assertIsNone(add_counts([])["f1"])
        self.assertEqual(add_counts([[0,1,0,1],[1,0,1,0]])["f1"],.5)
    def test_sealed_alternatives(self):
        p=D/"protocol"
        m=load(p/"mixedlocal.entries.json");q=load(p/"generic.entries.json")
        self.assertEqual({k:dict(r,question=None) for k,r in m.items()},{k:dict(r,question=None) for k,r in q.items()})
        self.assertEqual(len(set(v["question"] for v in q.values())),1)
        for k in ("evidence_key","order","count"):
            self.assertEqual(load(p/"mixedlocal.job.json")[k],load(p/"generic.job.json")[k])
        for k in ("entries","evidence_key","order","count","fixed"):
            self.assertEqual(load(p/"geoall.job.json")[k],load(p/"georule.job.json")[k])
        self.assertEqual(len(load(p/"geoall.entries.json")),494)
        self.assertEqual(len(m),593)
        self.assertEqual(len(TASKS)-1,18)
    def test_counter_examples(self):
        items=load(D/"protocol/missions/answers.json")
        f=D/"metrics/intent/cases.csv"
        with f.open(encoding="utf-8-sig") as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),len(items))
        for row in rows:
            if items[row["key"]]["group"]=="guard":
                self.assertFalse(row["replay_action"])
                self.assertEqual(row["agent_actual"],"False")
                self.assertEqual(row["rules_actual"],"False")
if __name__=="__main__":unittest.main()
