"""Create a local, distribution-safe evidence extract and check it in an empty directory."""
from __future__ import annotations
from evidence import *
from score import write_table
from paired import weights,coordinates
from overview_chart import render_chart
from tempfile import TemporaryDirectory
import shutil,subprocess,zipfile
FOLDER=D/"discussion"
NAMES=["base","uniform_2","fixed_2","oracle","uncertain_1","area_2","uncertain_2","knn_2","pool_balanced_2",
       "pool_uncertain_2","pool_area_2","pool_knn_2","pool_uncertain_8","all"]

def prepare():
    frozen()
    FOLDER.mkdir(exist_ok=True)
    info=load(D/"results.json")
    coverage=load(D/"coverage-results.json")
    check(info["counts_sha256"]==digest(D/"counts.npz") and
          coverage["decision_pin"]==digest(D/"coverage-decisions.npz"),"changed inputs")
    data=np.load(D/"counts.npz",allow_pickle=False)
    x=np.load(D/"first_pass.npz",allow_pickle=False)
    ok=x["ok"]
    choices=dict(np.load(D/"decisions.npz",allow_pickle=False))
    choices.update(dict(np.load(D/"coverage-decisions.npz",allow_pickle=False)))
    choices["oracle"]=choose(x["x"],ok,x["keys"],"fixed",2,{"slots":info["oracle"]["order"]})
    scored=info["metrics"]
    scored["pool_balanced_2"]=coverage["metrics"]
    val=np.load(D/"validation.npz",allow_pickle=False)
    lib=load(D/"library.json")["sizes"]["64"]
    order=np.array(lib["parents"])-1
    gain=val["base"][...,1:].sum(axis=2)-val["mean"][...,1:].sum(axis=2)
    check(val["x"][order][val["ok"][order]].tolist()==lib["archive"] and
          gain[order][val["ok"][order]].tolist()==lib["benefit"],"changed history")
    for split,file,inputs,outputs in (("val","validation.csv",val,val),("test","windows.csv",x,data)):
        rows=[]
        for j,i in np.ndindex(inputs["ok"].shape):
            valid=bool(inputs["ok"][j,i])
            row=dict(case=case_id(split,j+1,i),parent=j+1,position=i+1,eligible=int(valid))
            for col,v in zip(METHODS,inputs["x"][j,i]):
                row[col]=(int(v) if col in {"uncertain","area","edge"} else float(v)) if valid else ""
            for name in ("base","mean"):
                for col,q in zip(("TP","FP","FN"),outputs[name][j,i]):
                    row[name+"_"+col]=int(q) if valid else ""
            if split=="test":
                for method in NAMES:row[method]=int(choices[method][j,i])
            rows.append(row)
        write_table(FOLDER/file,rows)
    # Fixed multinomial draws for the two primary paired intervals. No coordinates exported.
    with (FOLDER/"resamples.csv").open("w",encoding="utf-8",newline="") as f:
        import csv
        w=csv.writer(f)
        for scheme,ids in (("scene",np.arange(128)),("geo3km",coordinates(128))):
            for draw in weights(np.unique(ids)):
                w.writerow([scheme,*draw])
    for path in ["per-parent.csv","recount.py","PROTOCOL.md","DESIGN.md","COVERAGE.md","policies.csv",
                 "selection-impact.csv","resampled.json","sensitivity.json","coverage-results.json"]:
        shutil.copyfile(D/path,FOLDER/path)
    render_chart(FOLDER/"budget.png")
    meta=dict(methods={k:scored[k] for k in NAMES},fixed_order=[i+1 for i in load(D/"library.json")["sizes"]["64"]["slots"]],
              digests={k:digest(FOLDER/k) for k in ["windows.csv","per-parent.csv","policies.csv","validation.csv","resamples.csv"]},
              primary=info["main_vs"]["fixed_2"],
              source=load(D/"collection-verified.json"),freeze=info["freeze_sha256"])
    save(FOLDER/"recount-meta.json",meta)
    proc=subprocess.run([sys.executable,"-I","-B",str(FOLDER/"recount.py")],check=True,capture_output=True,text=True)
    (FOLDER/"validation.txt").write_text(proc.stdout)
    print(proc.stdout[-167:])

def pack():
    final=D/"RSPi-Scene-C-research.zip"
    files=sorted(f for f in FOLDER.iterdir() if f.is_file() and f.name!="SHA256SUMS.txt")
    check((FOLDER/"README.md").is_file(),"missing discussion summary")
    for f in files:
        if f.suffix!=".png":
            t=f.read_text()
            check("/Users/" not in t and "wxid_" not in t and "API_KEY" not in t,"local identifier in "+f.name)
    (FOLDER/"SHA256SUMS.txt").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files))
    candidate=final.with_suffix(".tmp")
    with zipfile.ZipFile(candidate,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for file in files+[FOLDER/"SHA256SUMS.txt"]:z.write(file,file.name)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(candidate) as z:
            check(z.testzip() is None,"bad zip")
            z.extractall(root)
        for line in (root/"SHA256SUMS.txt").read_text().splitlines():
            pin,key=line.split("  ",1)
            check(digest(root/key)==pin,"archive changed")
        b=subprocess.check_output([sys.executable,"-B","-I","recount.py"],cwd=root)
        check(b==(FOLDER/"validation.txt").read_bytes(),"standalone reproduction drift")
    candidate.replace(final)
    print("Archive verified",final.name,digest(final))

if __name__=="__main__":
    prepare()
    if "--zip" in sys.argv:pack()
