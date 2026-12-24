"""Offline tests of the mixed-scene design, score formulas, input separation and workbench receipts."""
from monitor_score import *
from PIL import Image
from itertools import groupby
import unittest, argparse

class Scoring(unittest.TestCase):
    def test_direction_and_ignore(self):
        p=np.array([[0,1,1,1,255,1]],np.uint8)
        y=np.array([[0,1,0,0,1,255]],np.uint8)
        z=conf(p,y)
        self.assertEqual(z,dict(tn=1,fp=2,fn=0,tp=1,ignored=2))
        self.assertEqual(score(z)['f1'],.5)
        self.assertEqual(score(z)['recall'],1.)
        self.assertIsNone(metric([0,1,0,3])['f1'])
        self.assertTrue(np.isnan(f1(np.array([0,1,0,3]))))
        self.assertEqual(metric([0,1,1,3])["f1"],0.)
        with self.assertRaises(ValueError):conf(p[:,-1:],y[:,-1:])
    def test_tables(self):
        self.assertEqual(len(set(COMBOS.values())),12)
        self.assertEqual(len(METHODS),17)
        for i,ds in ((256,("road","land256","forest")),(512,("crop","land512","semantic"))):
            z={t:np.array([[int(k<2),int(k==2)]],np.uint8) for k,t in enumerate(COMPETITORS[i])}
            for d in ds:
                out=combined(d,i,z)
                for m,ts in COMBOS.items(): self.assertIs(out[m],z[ts[i==512]])
                self.assertIs(out["table_bifa"],z[table(d)])
                self.assertIs(out["table_cf"],z[table(d,CF)])
                self.assertEqual(out['strict_vote'].tolist(),[[int(i==512),0]])
                self.assertEqual(out['tie_vote'].tolist(),[[1,0]])
    def test_paired_points_and_reselection(self):
        self.assertEqual(tuple(MAIN),("road","land512","land256","semantic","forest","crop"))
        rows=[]
        for d in MAIN:
            for j in range(5 if d=="forest" else 2):
                counts=np.tile([0,1,1,0],(len(METHODS),1))
                counts[0]=[0,1,1,0] if d=="land256" else [1,0,0,1]
                counts[1 if j%2==0 else 2]=[1,0,0,1]
                rows.append(dict(domain=d,parent=str(j%2),counts=counts))
        _,a,b=agg(rows)
        self.assertAlmostEqual(a[0]['macro_f1'],.9)
        self.assertAlmostEqual(a[0]['f1_256'],2/3)
        self.assertAlmostEqual(a[0]['f1_512'],1)
        self.assertEqual(b,'fixed_01')
        self.assertAlmostEqual(a[1]['macro_f1'],.52)
        boot=paired(rows,b,200)
        self.assertEqual(set(boot['units'].values()),{2})
        self.assertAlmostEqual(boot['agent']['low'],.9)
        self.assertLessEqual(boot['versus_reselected']['high'],boot['versus_static_best']['high'])
        for r in rows:r['counts'][1:]=r['counts'][0]
        self.assertEqual(paired(rows,b,100)['versus_reselected']['low'],0.)
        self.assertEqual(paired(rows,b,100)['versus_reselected']['high'],0.)
    def test_independent_recount(self):
        import tempfile
        import recount
        from extra_publish import masked
        self.assertEqual(tuple(recount.MODELS),tuple(METHODS))
        self.assertIsNone(masked(np.full((2,2),255),np.ones((2,2))))
        rows=[];raw=[]
        for g in MAIN:
            size=256 if g in recount.SMALL else 512
            for n in range(6):
                masks={m:np.full((size,size),0,np.uint8) for m in COMPETITORS[size]}
                for i,pred in enumerate(masks.values()):pred[:(i+1)*10,:]=(n+i)%2
                m=combined(g,size,masks)
                m["agent"]=masks[COMPETITORS[size][n%len(masks)]]
                y=np.zeros_like(m["agent"]);y[:8+n]=1
                y[:5,:3]=0
                sample=g+str(n);parent=str(n//2 if g=="forest" else n)
                data=np.stack([counts_vec(m[c],y) for c in METHODS])
                rows.append(dict(id=sample,parent=parent,domain=g,counts=data))
                raw.extend(dict(id=sample,parent=parent,domain=g,method=c,**as_matrix(v)) for c,v in zip(METHODS,data))
        _,summary,best=agg(rows)
        boot=paired(rows,best,231)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            csvout(d/"counts.csv",raw);csvout(d/"totals.csv",summary)
            y=recount.audit(d,231)
            self.assertEqual(y["checks"][0]["winner"],best)
            for key,z in y["bootstrap"].items():
                for f in ("low","high","included"):self.assertAlmostEqual(z[f],boot[key][f])
            with self.assertRaises(ValueError):
                csvout(d/"counts.csv",raw[:-1]);recount.audit(d)
            with self.assertRaises(ValueError):
                csvout(d/"counts.csv",raw+[raw[0]]);recount.audit(d)
            with self.assertRaises(ValueError):
                raw[0]["tp"]+=1;csvout(d/"counts.csv",raw);recount.audit(d)
    def test_any_candidate_requires_other_side(self):
        for k in ("road","semantic","crop","forest"):
            self.assertEqual(table(k),table(k,CF))
        self.assertNotEqual(table("land256"),table("land256",CF))
        self.assertEqual(table("land512"),table("land512",CF))
        self.assertEqual(len([m for m in COMBOS.values() if ROAD in m]),3)

def input_audit():
    root=D/"protocol"
    a,b=(load(root/(name+".job.json")) for name in ("mixedrule","mixedlocal"))
    for field in ("order","entries","evidence_key","code","reset_after","count"):
        check(a[field]==b[field],"matched jobs differ in "+field)
    check(a["fixed"] and not b["fixed"] and a["mode"]=="rules" and b["mode"]=="local","control assignment")
    for path,h in a["code"].items():pinned(Path(path),h)
    for name in ("mixedrule","mixedlocal"):
        q=load(pinned(root/(name+".entries.json"),a["entries"]))
        labels=load(pinned(root/(name+".answers.json"),a["evidence_key"]))
    order=sorted(q,key=mixed_key)
    check(len(q)==a["count"]==593 and set(q)==set(labels) and order==a["order"],"missing requests")
    targets={r["target"] for r in labels.values()}
    slots=Counter();pairs=set();unordered=set();seen=Counter();sizes=Counter();unique=Counter()
    questions=defaultdict(set);parents=defaultdict(set);source=Counter()
    seq=[];blocks=Counter()
    for k in order:
        item=q[k];validate(item)
        ans=labels[k];dim=ans["size"];t=ans["task"];d=ans["domain"];seq.append(t)
        check(t in ("T02","T03","T04","T05","T06") and d in MAIN,"unapproved task")
        check(set(item["inputs"])=={"before","after"} and not targets.intersection(item["pins"]),"target exposed")
        check(list(COMPETITORS[dim])==item["controls"],"control candidates differed")
        check(not re.search(r'T[0-9]{2}|DSIFN|SYSU|SECOND|CLCD|JL1|RB-SCD|[a-z]+/|K[0-9a-f]{12}',item["question"],re.I),"unexpected identifier")
        slots[json.dumps(field_names(item["inputs"]),sort_keys=True)]+=1
        sizes[dim]+=1;source[d]+=1;questions[t].add(item["question"]);parents[d].add(ans["parent"])
        px=[]
        for role in ("before","after"):
            with Image.open(item["inputs"][role]) as im:
                check(im.size==(dim,dim) and im.mode=="RGB","wrong size or channels")
                z=hashlib.sha256(im.tobytes()).hexdigest()
                px.append(z);seen[z]+=1
        pairs.add(tuple(px));unordered.add(tuple(sorted(px)))
        unique[px[0]==px[1]]+=1
    check(len(slots)==1 and len(set.union(*questions.values()))==30,"question or input metadata drift")
    check(dict(sizes)=={256:405,512:188} and source==Counter(road=25,land512=48,land256=48,semantic=20,forest=332,crop=120),"balance")
    switches=sum(x!=y for x,y in zip(seq,seq[1:]))
    check(switches==376 and sum(sizes[n]*len(COMPETITORS[n]) for n in sizes)==2184,"unexpected task mix")
    out=dict(n=len(seq),sources=dict(source),tasks=dict(Counter(seq)),questions={t:len(qs) for t,qs in questions.items()},
        parents={g:len(v) for g,v in parents.items()},sizes=dict(sizes),switches=switches,longest_streak=max(len(list(v)) for _,v in groupby(seq)),
        distinct_rgb_pairs=len(pairs),distinct_allow_reversal=len(unordered),distinct_frames=len(seen),
        same_before_after=unique[True],blind_input_signatures=dict(slots),entry=a["entries"],grading=a["evidence_key"],
        order=hashlib.sha256("\n".join(order).encode()).hexdigest(),code_files=len(a["code"]))
    print(json.dumps(out,ensure_ascii=False))
    save(D/"metrics"/"input-audit.json",out)
    return out

def registration(mode,folder):
    doc=load(folder/"published.json");pub=load(folder/"publication.json")
    w=load(D/"logs"/("web-"+mode+".json"))
    for key in ("task","batch","report"):check(w[key]==doc[key],"web receipt mismatch")
    check(pub["batch"]==doc["batch"] and w["method"]=="RSPi WebSocket","release mismatch")
    check(any(e["type"]=="rspi-report" for e in w["frames"]),"no report event")
    folder2=ROOT/"workbench/project/outputs"/doc["task"]
    check(Path(doc["report"])==folder2/"report.md","unexpected destination")
    pinned(folder2/"report.md",doc["reportHash"])
    manifest=load(folder2/"manifest.json")
    check(manifest["status"]=="done","unclosed workbench task")
    check(set(Path(p).name for p in doc["files"])==set(pub["artifacts"]),"missing file names")
    for f,h in pub["digests"].items():
        pinned(folder/f,h);pinned(folder2/"agent"/f,h)
    return dict(session=w["session"],mode=mode,task=w["task"],batch=w["batch"],utc=w["utc"],
          report_sha256=doc["reportHash"],artifacts=pub["digests"])

def check_workbench(modes):
    out={}
    for mode in modes:
        b=load(D/"logs"/("web-"+mode+".json"))["batch"]
        folder=D/"metrics" if mode=="overview" else D/("panels" if mode in ("mixed","control","generic","sensors","sensorcheck") else "runs")/b
        r=registration(mode,folder/"report");out[mode]=r
        print(mode,b,r["task"],len(r["artifacts"]),"verified")
    if "mixed" in out and "control" in out:
        batch=out["mixed"]["batch"]
        h=load(D/"metrics/monitoring"/batch/"metrics.json")
        check(h["fixed"]["batch"]==out["control"]["batch"] and h["agent"]["batch"]==batch,"unmatched reports")
        check(h["fixed"]["order_sha256"]==h["agent"]["order_sha256"]==load(D/"metrics/input-audit.json")["order"],"sequence drift")
        check(h["fixed"]["totals"]["fixed_verified"]==2184,"incomplete fixed runs")
        check(out["control"]["utc"]<out["mixed"]["utc"],"report order")
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",action="store_true")
    parser.add_argument("--web",nargs="+",default=[])
    args=parser.parse_args()
    ok=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Scoring))
    if not ok.wasSuccessful():raise SystemExit(1)
    if args.data:input_audit()
    if args.web:
        proofs=check_workbench(args.web)
        save(D/"metrics"/("web-"+"-".join(args.web)+".json"),proofs)
