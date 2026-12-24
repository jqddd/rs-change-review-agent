"""Offline provenance and reconstruction from original sources. Never reads model predictions."""
from monitor_audit import *
from pairs import stream,code
from PIL import Image
import re,zipfile,zlib
DATA=D/"data"
def file_id(path,entry):
    check(path.stat().st_size==entry["size"],"incorrect file size")
    if entry.get("lfs"):
        check(sha(path)==entry["lfs"]["oid"],"wrong hosted file")
    else:
        name=entry.get("sha",entry.get("oid"))
        check(hashlib.sha1(f"blob {entry['size']}\0".encode()+path.read_bytes()).hexdigest()==name,"wrong public blob")
    return sha(path)
def provenance():
    sources={}
    pins={"dsifn":"a6b05b19d9e3a166d8161951c9d43d63e5a3b282c0ad65349916a477b672c31f",
          "sysu":"1e60d11416b5b6824881e227de69ecb9b79a3b2474c7472240dedb7d5c121617",
          "clcd":"0f859bd7fea302ae03d28fd94894ee6c15ee0049131b207543dc6b9f8748cfda"}
    for name,pin in pins.items():
        info=load(DATA/"info"/(name+".json"))
        files=list((DATA/name).glob("*.parquet"))
        check(len(files)==1,"source shard count")
        f=pinned(files[0],pin)
        row=next(k for k in info["siblings"] if Path(k["rfilename"]).name==f.name)
        check(row["size"]==f.stat().st_size and row["lfs"]["sha256"]==pin,"public checksum mismatch")
        sources[name]=dict(revision=info["sha"],file=f.name,sha256=pin)
    r=load(DATA/"info/road.json")
    refs=[x for x in r["tree"] if re.fullmatch(r'dataset_samples/(T1|T2|Label)/\d+\.tif',x["path"])]
    parts={k:{Path(z["path"]).stem for z in refs if "/"+k+"/" in z["path"]} for k in ("T1","T2","Label")}
    shared=set.intersection(*parts.values())
    check(len(shared)==25,"road named pairs")
    hashed=[file_id(DATA/"road"/e["path"],e) for e in refs if Path(e["path"]).stem in shared]
    check(len(hashed)==75,"triplets")
    sources["road"]=dict(revision=r["sha"],files=len(hashed),excluded=sorted(set.union(*parts.values())-shared),
                 sha256=hashlib.sha256("".join(sorted(hashed)).encode()).hexdigest())
    trees=load(DATA/"info/forest.json")
    trees=[z for z in trees if re.fullmatch(r"images/test/(A|B|label)/test[_-][0-9]+\.png",z["path"])]
    hashed=[file_id(DATA/"forest"/e["path"],e) for e in trees]
    check(len(hashed)==249,"unpaired tree data")
    sources["forest"]=dict(files=len(hashed),sha256=hashlib.sha256("".join(sorted(hashed)).encode()).hexdigest(),
        revision="60a648583f839778ad32a51df232eb62c5b218ef")
    folder=DATA/"second"
    with zipfile.ZipFile(folder/"directory") as pkg:
        files=[(x,"SECOND/"+x.name) for x in (folder/"train.txt",folder/"test.txt")]
        for kind in ("T1","T2","GT_CD","GT_T1","GT_T2"):
            files+= [(p,"SECOND/test/"+kind+"/"+p.name) for p in (folder/kind).glob("*.png")]
        for p,k in files:
            row=pkg.getinfo(k)
            check(row.file_size==p.stat().st_size and zlib.crc32(p.read_bytes())==row.CRC,"archived CRC mismatch")
        check(len(files)==102,"missing SECOND file")
        splits=[{Path(v).stem for v in (folder/(k+".txt")).read_text().split()} for k in ("train","test")]
        check(not set.intersection(*splits),"overlap in SECOND lists")
        sources["second"]=dict(record=15479555,files=len(files),directory=sha(folder/"directory"),independent_ids=True)
    return sources
def reconstruct():
    sources=provenance()
    cfg=load(D/"protocol/mixedlocal.job.json")
    items=load(pinned(D/"protocol/mixedlocal.entries.json",cfg["entries"]))
    q=load(pinned(D/"protocol/mixedlocal.answers.json",cfg["evidence_key"]))
    seen=set();bydomain=Counter()
    for group,d,n in (("road","road",25),("land512","dsifn",48),("land256","sysu",48),("semantic","second",20),("forest","forest",332),("crop","clcd",120)):
        for key,before,after,truth in stream(d,"test",n):
            k=code(d,"test",key)
            check(k not in seen and k in items,"new or duplicate sample")
            seen.add(k)
            item=items[k];ref=q[k]
            check(ref["domain"]==group and ref["sample"]==key and ref["parent"]==key.split("#")[0],"source, name or parent changed")
            for role,arr in (("before",before),("after",after)):
                p=item["inputs"][role]
                with Image.open(pinned(Path(p),item["pins"][p])) as src:
                    check(np.array_equal(np.asarray(src),arr),"changed RGB input")
            check(np.array_equal(truth,readmask(pinned(Path(ref["target"]),ref["target_sha256"]))),"mask reconstruction changed")
            bydomain[group]+=1
        check(bydomain[group]==n,"incorrect source size")
        print(group,n,"reconstructed",flush=True)
    check(seen==set(items)==set(q) and len(seen)==593,"wrong original sample support")
    data=dict(n=len(seen),per_source=bydomain,sources=sources,rebuild=sha(D/"pairs.py"),audit=sha(Path(__file__)))
    save(D/"metrics/sources.json",data)
    return data
if __name__=="__main__":reconstruct()
