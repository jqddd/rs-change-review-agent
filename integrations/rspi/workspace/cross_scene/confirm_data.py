"""Prepare a second change-monitoring set before running any follow-up strategy.

Existing datasets, detector internals, workflow order and earlier results remain read-only.
"""
from setup_tools import *
from pairs import read,binary,store_pair
from confirm_questions import PROMPTS
from sample_data import choose,Remote
from mcp_services.cross_scene.tasks import mixed_key,COMPETITORS,check,validate
from scripts.prepare_clcd_cropped_pairs import ROLES,read_rows,assemble
from PIL import Image
from collections import Counter,defaultdict
from pathlib import Path
import zipfile,io,json,re,cv2,pyarrow.parquet as pq,numpy as np
from confirm_download import RAW,META,HERE
SPECS={
 "road":("T02","LEVIR-MCI",192,256),
 "land256":("T03","SYSU-CD",100,256),
 "land512":("T03","DSIFN-CD",100,512),
 "semantic":("T04","SECOND",100,512),
 "forest":("T05","JL1-CD-Trees",324,256),
 "forest480":("T05","Forest-Change",33,256),
 "crop":("T06","CLCD",120,512)}
PINS={
 "road":("8f7d52298fa3ca32aec983e84addef80f61ad7d981c0ff97a92c5880c4b83e9d","LEVIR-MCI-dataset.zip"),
 "forest480":("424931a075f00f8cf21d4d2f622df688de559494844df4876b59bde13d3d855d","Forest-Change-dataset.zip"),
 "land256":("1e60d11416b5b6824881e227de69ecb9b79a3b2474c7472240dedb7d5c121617","test-00000-of-00003-64a36a60d556358d.parquet"),
 "land512":("4bdf2371ddcf2c2431128b2255246cae993efa9d2aa27e33df301c21d0107565","val-00000-of-00001.parquet"),
 "crop":("402fcc1793f1d0f00ba047c109843c641aed7e99d4bf9d38a6f516a76e9a5f6f","val-00000-of-00001-3ad7e27abb77f8c4.parquet")}
def emit(path,payload):
    if path.exists():
        check(load(path)==payload,"refusing to replace "+path.name)
    else:save(path,payload)
def digest(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()
def verify_file(src):
    domain={"land512":"dsifn","land256":"sysu","road":"road","forest480":"forest","crop":"clcd"}[src]
    pin,name=PINS[src]
    loc=D/"data" if src=="land256" else RAW
    f=loc/domain/name
    check(sha(f)==pin,"different archive "+src)
    return f
def order(values,domain):
    return choose(values,"next-public-20261223-"+domain,len(values))
def records(domain):
    if domain=="road":
        z=zipfile.ZipFile(verify_file(domain))
        with z:
            paths=[n for n in z.namelist() if not n.startswith("__MACOSX/") and re.search(r"(?:^|/)test/A/test_[0-9]+\.png$",n)]
            check(len(paths)>1000,"missing test images")
            prefix,={name.split("/A/")[0] for name in paths}
            auth=(S/"Multi_change/data/LEVIR_MCI/test.txt").read_text().splitlines()
            names={Path(p).name for p in paths}
            check(not set(auth)-names,"repository test ID not in publisher archive")
            for k in order(set(auth)&names,domain):
                f=[prefix+"/"+v+"/"+k for v in ("A","B","label")]
                check(all(0<z.getinfo(v).file_size<3_000_000 for v in f),"unbounded archive member")
                a,b,t=(read(z.read(v)) for v in f)
                if t.ndim==3:t=t[...,0]
                check(np.isin(t,[0,128,255]).all() and a.shape==b.shape==(256,256,3),"MCI raw encoding")
                yield [(k,a,b,np.uint8(t==128))]
    elif domain=="forest480":
        with zipfile.ZipFile(verify_file(domain)) as z:
            base="Forest-Change-dataset/images/test/"
            names=[Path(n).name for n in z.namelist() if re.fullmatch(base+r"A/test_[0-9]+\.png",n)]
            check(len(names)==len(set(names))==33,"wrong author split")
            for k in order(names,domain):
                a,b,y=[read(z.read(base+v+"/"+k)) for v in ("A","B","label")]
                check(a.shape==b.shape==(480,480,3) and y.shape==(480,480),"not the published forest source")
                # Identical offline conversion to source/scripts/evaluate_forest_review.py:48-53.
                triplet=[cv2.resize(v,(256,256),interpolation=cv2.INTER_LINEAR) for v in (a,b,np.uint8(y!=0))]
                yield [(k,*triplet)]
    elif domain=="forest":
        model=load(META/"jlval.json")
        records={v["path"]:v for v in model if v["type"]=="file"}
        names={Path(v).name for v in records if re.fullmatch(r"images/val/A/val_\d+.png",v)}
        check(len(names)==81,"wrong JL1 split")
        for k in order(names,domain):
            arrays=[]
            for role in ("A","B","label"):
                name=f"images/val/{role}/{k}"
                path=RAW/"jl"/name;v=records[name];blob=path.read_bytes()
                check(len(blob)==v["size"],"wrong file length")
                if "lfs" in v:check(sha(path)==v["lfs"]["oid"],"JL1 data differ")
                else:check(hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()==v["oid"],"JL1 object differs")
                arrays.append(read(blob,role!="label"))
            a,b,t=arrays;t=binary(t)
            check(a.shape==b.shape==(512,512,3) and t.shape==(512,512),"bad pair")
            group=[]
            for j in range(4):
                ii,jj=divmod(j,2)
                sl=np.s_[ii*256:ii*256+256,jj*256:jj*256+256]
                group.append((k+"#"+str(j),a[sl],b[sl],t[sl]))
            yield group
    elif domain in ("land256","land512"):
        f=verify_file(domain)
        t=pq.ParquetFile(f)
        roles=("imageA","imageB","label") if domain=="land256" else ("t1_image","t2_image","change_mask")
        previous={int(r["sample"]) for r in load(D/"protocol/mixedlocal.answers.json").values() if r["domain"]==domain}
        candidates=set(range(t.metadata.num_rows))
        if domain=="land256":candidates-=previous
        indices=order(candidates,domain)
        # Read bounded chunks. Additional rows are considered only for a duplicate input.
        off=0
        while off<len(indices):
            idx=indices[off:off+116]
            raw={};start=0
            for batch in t.iter_batches(columns=list(roles),batch_size=20):
                for j,a in enumerate(batch.to_pylist(),start):
                    if j in idx:raw[j]=[a[v]["bytes"] for v in roles]
                start+=batch.num_rows
            for j in idx:
                a,b,y=[read(blob,n<2) for n,blob in enumerate(raw[j])]
                yield [(str(j),a,b,binary(y))]
            off+=len(idx)
    elif domain=="crop":
        rows=read_rows(verify_file(domain),120)
        for ix in order(list(range(120)),domain):
            a,b,y=[assemble([read(rows[4*ix+n][role]["bytes"],j<2) for n in range(4)]) for j,role in enumerate(ROLES)]
            yield [(str(ix),a,b,binary(y))]
    elif domain=="semantic":
        root=RAW/"second";src=D/"data/second"
        keys=load(root/"ids.json")
        expected={Path(k).stem for k in (src/"test.txt").read_text().split()}
        prev={Path(v["sample"]).stem for v in load(D/"protocol/mixedlocal.answers.json").values() if v["domain"]=="semantic"}
        check(keys==choose(expected-prev,"new-semantic-20261223",100),"inconsistent SECOND selection")
        remote=Remote("https://zenodo.org/api/records/15479555/files/SECOND.zip/content",3837645776,root,src/"directory")
        for key in keys:
            v=[]
            for role in ("T1","T2","GT_CD","GT_T1","GT_T2"):
                filename=key+".png";dest=root/role/filename
                check(dest.is_file(),"missing public SECOND source file")
                arr=read(remote.read("SECOND/test/"+role+"/"+filename,dest),role in ("T1","T2"))
                if role in ("GT_T1","GT_T2"):
                    check(arr.shape==(512,512) and np.isin(arr,range(7)).all(),"wrong semantic mask")
                v.append(arr)
            a,b,t=v[:3]
            yield [(filename,a,b,binary(t))]
    else:raise KeyError(domain)
def build():
    old=load(D/"protocol/mixedlocal.entries.json")
    old_aux=load(D/"protocol/geoall.entries.json")
    first_texts={r["question"] for name in ("mixedlocal","generic","geoall") for r in load(D/f"protocol/{name}.entries.json").values()}
    first_texts.update(r["question"] for r in load(D/"protocol/missions/requests.json").values())
    new_texts={q for opts in PROMPTS.values() for q in opts}
    check(len(new_texts)==50 and not new_texts&first_texts,"test prompt overlap")
    first=set()
    for row in old.values():
        for path in row["inputs"].values():
            with Image.open(path) as im:first.add(digest(np.asarray(im)))
    check(len(first)==1186,"original frames")
    seen=set(first);manifest={};answers={};program={};dropped=[];counts=Counter();parents=Counter()
    for domain,(task,label,n,side) in SPECS.items():
        for group in records(domain):
            keys=[digest(arr) for row in group for arr in row[1:3]]
            if len(set(keys))!=len(keys) or set(keys)&seen:
                dropped.append({"domain":domain,"parent":group[0][0].split("#")[0],"reason":"duplicate frame"});continue
            seen.update(keys);parents[domain]+=1
            for rec in group:
                check(rec[3].shape==(side,side) and np.isin(rec[3],[0,1]).all(),"bad target encoding")
                item=store_pair("next-"+domain,"val" if domain in ("crop","forest","land512") else "test",rec,side)
                k=item["id"];ins=item["paths"];hashes=item["hashes"]
                check(k not in manifest and k not in old and k not in old_aux,"identity conflict")
                question=PROMPTS[task][counts[domain]%10]
                entry=dict(inputs={s:ins[s] for s in ("before","after")},pins={ins[s]:hashes[s] for s in ("before","after")},question=question,controls=list(COMPETITORS[side]))
                validate(entry)
                manifest[k]=entry
                answers[k]=dict(domain=domain,source=label,task=task,sample=item["key"],parent=item["parent"],size=side,
                            target=ins["target"],target_sha256=hashes["target"])
                if domain=="semantic":
                    files={role:RAW/"second"/loc/item["key"] for role,loc in (("semantic_before","GT_T1"),("semantic_after","GT_T2"))}
                    answers[k]["semantic"]={r:dict(path=str(p),sha256=sha(p)) for r,p in files.items()}
                program[k]=dict(before=digest(rec[1]),after=digest(rec[2]),raw_id=item["key"],split=item["split"],source=label)
                counts[domain]+=1
            if counts[domain]>=n:break
        print(domain,counts[domain],parents[domain],flush=True)
        check(0<counts[domain]<=n,"missing domain")
    order1=sorted(manifest,key=mixed_key)
    seq=[answers[k]["task"] for k in order1]
    check(len(seen)-len(first)==len(order1)*2 and len({i["question"]for i in manifest.values()})==50,"uniqueness")
    stats=dict(n=len(order1),sources=dict(counts),parents=dict(parents),tasks=dict(Counter(seq)),first_frames=len(first),fresh_frames=len(seen-first),
        overlapping_frames=len((seen-first)&first),excluded=dropped,wordings=50,different_from_first=True,
        changes=sum(x!=y for x,y in zip(seq,seq[1:])),expected_controls=sum(len(q["controls"]) for q in manifest.values()),
        order_sha256=hashlib.sha256("\n".join(order1).encode()).hexdigest(),index=sha(Path(__file__)),version=sha(D/"protocol/FOLLOWUP.md"))
    for tag,doc in (("gallery",program),("fresh.inputs",manifest),("fresh.labels",answers),("sources",stats)):
        emit(HERE/(tag+".json"),doc)
    print(stats["changes"],"switches",len(dropped),"excluded",stats["expected_controls"],"controls")
if __name__=="__main__":build()
