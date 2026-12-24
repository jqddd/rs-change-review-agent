"""Receipt verification and label isolation for local RSPi Scene C comparisons."""
from __future__ import annotations
import hashlib,io,json,sys,zipfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
S=D.parent/"source"
sys.path.insert(0,str(S))
from mcp_services.scene_c.review_policy import METHODS,HISTORY,features,choose,priority

def check(ok, why):
    if not ok: raise ValueError(why)
def load(p):
    return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p)
    tmp=p.with_suffix(".temp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)
def digest(p):
    with Path(p).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def now():
    return datetime.now(timezone.utc).isoformat()
def sha(data):
    return hashlib.sha256(data).hexdigest()
def mask_hash(a):
    b=io.BytesIO()
    Image.fromarray(a.astype("uint8")).save(b,format="PNG")
    return sha(b.getvalue())
CFG=load(D/"study.json")
PIN=digest(D/"study.json")
TOOLS=["rs_inspect_pair_grid","rs_check_image_quality","rs_tinycd_detect_buildings",
       "rs_review_change_mask","rs_summarize_change_statistics"]
REVIEW=["rs_snunet_c16_detect_buildings",*TOOLS[3:]]
def validate_calls(row,eligible,reviewed):
    a=[c["tool"] for c in row["first"]]
    b=[c["tool"] for c in row.get("second",[])]
    check(a==(TOOLS if eligible else TOOLS[:len(a)]) and len(a)>=1, row["case"]+" primary calls")
    check(b==((REVIEW[:len(b)] if row.get("fallback") else REVIEW) if reviewed else []),
          row["case"]+" secondary calls")
    check(all(c["success"] for c in row["first"]+row.get("second",[])),row["case"]+" transport failure")
    check(eligible==(row["outcome"]=="estimate"),"eligibility")
    check(not reviewed or (eligible and len(b)>0),"review of a blocked input")

def case_id(split,n,i):
    return f"{split}_{n:03d}_{i:02d}"
def receipt(split,n):
    f=D/"pairs"/split/f"{n:03d}.json"
    r=load(f)
    z=f.with_suffix(".npz")
    check(r["config"]==PIN and r["split"]==split and r["number"]==n and len(r["cases"])==16,
          "unexpected receipt "+str(f))
    check(digest(z)==r["npz"],"prediction archive changed")
    return r,z,digest(f)

def first_pass(split):
    """Reads only the primary probability field and eligibility for test-time choices."""
    N=CFG["archives"][split]["count"]
    x=np.zeros((N,16,len(METHODS)))
    ok=np.zeros((N,16),bool)
    keys=[]
    pins=[]
    for j in range(N):
        r,z,h=receipt(split,j+1)
        pins.append(h)
        with np.load(z,allow_pickle=False) as field:
            ok[j]=field["ok"]
            p=field["primary"]
        check(ok[j].sum()==r["accepted"],"eligibility count")
        for i,row in enumerate(r["cases"]):
            name=case_id(split,j+1,i)
            check(row["case"]==name and row["slot"]==i and row["meta"]["archive"]==CFG["archives"][split]["sha256"],
                  "wrong identity")
            keys.append(name)
            if ok[j,i]:
                x[j,i]=features(p[i])
                check(x[j,i,1]==row["primary"]["pixels"],"first mask area drift")
    return x,ok,keys,pins

def tile_label(z,split,n,counts=None):
    raw=z.read(f"label/{split}_{n}.png")
    a=np.array(Image.open(io.BytesIO(raw)).convert("L"))
    check(a.shape==(1024,1024) and a.dtype==np.uint8,"bad label shape or coding")
    if counts is not None: counts[:]=np.bincount(a.ravel(),minlength=256)
    return (a>=128).reshape(4,256,4,256).transpose(0,2,1,3).reshape(16,256,256)

def confusion(m,y):
    m=m.astype(bool)
    count=lambda v: np.count_nonzero(v,axis=(1,2))
    tp=count(m&y)
    return np.column_stack((tp,count(m)-tp,count(y)-tp))

def frozen():
    seal=load(D/"freeze.json")
    for path,h in seal["files"].items():
        check(digest(D/path)==h,"changed frozen artifact "+path)
    return seal

def evaluate(split,pins):
    """Computes TP/FP/FN on the published grid. Blocked tiles are counted separately."""
    if split=="test":
        check(frozen()["receipts"]==pins,"results changed after decisions were frozen")
    a=CFG["archives"][split]
    check(digest(a["path"])==a["sha256"],"ground truth archive changed")
    N=a["count"]
    result={k:np.zeros((N,16,3),np.int64) for k in ("base","mean","single")}
    result["label_values"]=np.zeros((N,256),np.int64)
    result["gt"]=np.zeros((N,16),np.int64)
    result["times"]=np.zeros((N,16,2))
    result["fallback"]=np.zeros((N,16),bool)
    with zipfile.ZipFile(a["path"]) as zipf:
        for j in range(N):
            n=j+1
            r,z,h=receipt(split,n)
            check(h==pins[j],"stale receipt")
            raw=[sha(zipf.read(f"{side}/{split}_{n}.png")) for side in ("A","B")]
            y=tile_label(zipf,split,n,result["label_values"][j])
            result["gt"][j]=y.sum(axis=(1,2))
            with np.load(z,allow_pickle=False) as field:
                eligible=field["ok"]
                p,q,m,s=(field[k] for k in ("primary","secondary","final","sn_mask"))
            for i,row in enumerate(r["cases"]):
                check(row["meta"]["members"]==raw and row["meta"]["xywh"]==[i%4*256,i//4*256,256,256],"grid drift")
                validate_calls(row,bool(eligible[i]),bool(eligible[i]))
                result["times"][j,i]=[row["primary_ms"],row.get("secondary_ms",0)]
                if not eligible[i]:continue
                check(mask_hash(p[i]>.5)==row["primary"]["mask_sha256"],"wrong primary prediction")
                check(np.isfinite(q[i]).all() and q[i].min()>=0 and q[i].max()<=1,"bad expert tensor")
                check(not np.any(((q[i]>.5)!=s[i])&(abs(q[i]-.5)>1e-6)),"wrong SNUNet")
                if row.get("fallback"):
                    result["fallback"][j,i]=True
                    check(np.array_equal(m[i],p[i]>.5),"bad fallback")
                else:
                    check(mask_hash(m[i])==row["secondary"]["mask_sha256"] and
                          np.array_equal(m[i],(p[i]+q[i])>1.0),"wrong review mask")
            for key,binary in [("base",p>.5),("mean",m),("single",s)]:
                result[key][j]=confusion(binary,y)*eligible[:,None]
    return result

def errors(t):
    return t[...,1]+t[...,2]
def gain(data):
    return errors(data["base"])-errors(data["mean"])
