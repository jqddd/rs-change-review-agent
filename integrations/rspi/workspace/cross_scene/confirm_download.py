"""Fetch public, independently pinned observations for a separate workbench confirmation."""
from sources import *
from sample_data import Remote,choose
import zipfile
HERE=D/"confirmation"
RAW=HERE/"raw"
META=HERE/"metadata"
def catalog():
    urls=dict(road=BASE+"lcybuaa/LEVIR-MCI?blobs=true",
      forest=BASE+"JimmyBrocko/Forest-Change?blobs=true",
      jl=BASE+"JimmyBrocko/JL1-CD-Trees/tree/60a648583f839778ad32a51df232eb62c5b218ef/images?recursive=false",
      jlval=BASE+"JimmyBrocko/JL1-CD-Trees/tree/60a648583f839778ad32a51df232eb62c5b218ef/images/val?recursive=true&limit=1000")
    def one(k):
        file=transfer(urls[k],META/(k+".json"),retries=3)
        meta=json.loads(file.read_text())
        print(k,len(meta) if type(meta)==list else (meta["sha"],len(meta["siblings"])),flush=True)
    collect("pinned references",urls,one,3)
def fetch_val(k):
    info=get(k)
    item,=[r for r in info["siblings"] if re.fullmatch(r"data/val-.*\.parquet",r["rfilename"])]
    url="https://huggingface.co/datasets/"+info["id"]+"/resolve/"+info["sha"]+"/"+item["rfilename"]
    whole(url,RAW/k/Path(item["rfilename"]).name,item["size"],item["lfs"]["sha256"],workers=3,step=2**21)
def fetch_second(n):
    orig=DATA/"second"
    root=RAW/"second"
    root.mkdir(parents=True,exist_ok=True)
    url="https://zenodo.org/api/records/15479555/files/SECOND.zip/content"
    tail=orig/"directory"
    assert sha(tail)=="e22e328ddd0fc06a4da6781f53d0856e16e5e73ca19d490bbf86b6999065bf92"
    remote=Remote(url,3837645776,root,tail)
    groups={k:{Path(v).stem for v in remote.read(f"SECOND/{k}.txt",orig/f"{k}.txt").decode("utf8").split()} for k in ("train","test")}
    assert not groups["train"]&groups["test"]
    previous={Path(v).stem for v in (orig/"GT_CD").glob("*.png")}
    assert len(previous)==20
    ids=choose(groups["test"]-previous,"new-semantic-20261223",n)
    tasks=[(key,role) for key in ids for role in ("T1","T2","GT_CD","GT_T1","GT_T2")]
    def one(task):
        k,role=task
        assert re.fullmatch(r"\d+",k)
        remote.read(f"SECOND/test/{role}/{k}.png",root/role/(k+".png"))
    collect("independent SECOND",tasks,one,2)
    (root/"ids.json").write_text(json.dumps(ids,indent=2)+"\n")
def fetch_zip(k):
    sources={"road":("dff09c709999b5b1f1f1806024811c65a6b14dfe","8f7d52298fa3ca32aec983e84addef80f61ad7d981c0ff97a92c5880c4b83e9d","lcybuaa/LEVIR-MCI","LEVIR-MCI-dataset.zip"),
             "forest":("e8b25bf09c85ec85633d1b1b554f7bb23e47724d","424931a075f00f8cf21d4d2f622df688de559494844df4876b59bde13d3d855d","JimmyBrocko/Forest-Change","Forest-Change-dataset.zip")}
    version,checksum,repo,name=sources[k]
    meta=json.loads((META/(k+".json")).read_text())
    it,=[r for r in meta["siblings"] if r["rfilename"]==name]
    assert meta["sha"]==version and meta["id"]==repo and it["lfs"]["sha256"]==checksum
    url="https://huggingface.co/datasets/"+repo+"/resolve/"+version+"/"+name
    whole(url,RAW/k/name,it["size"],checksum,workers=3,step=4*2**20)
def fetch_tree():
    rows=json.loads((META/"jlval.json").read_text())
    rows=[r for r in rows if re.fullmatch(r"images/val/(A|B|label)/val_\d+.png",r["path"])]
    assert len(rows)==243
    def one(r):
        url="https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees/resolve/60a648583f839778ad32a51df232eb62c5b218ef/"+r['path']
        dst=transfer(url,RAW/"jl"/r["path"],r["size"])
        if "lfs" in r:assert sha(dst)==r["lfs"]["oid"]
        else:assert hashlib.sha1(f"blob {r['size']}\0".encode()+dst.read_bytes()).hexdigest()==r["oid"]
    collect("JL1 validation",rows,one,3)
if __name__=="__main__":
    for name in sys.argv[1:]:
        if name=="info":catalog()
        elif name in ("road","forest"):fetch_zip(name)
        elif name=="jlval":fetch_tree()
        elif name in ("dsifn","clcd"):fetch_val(name)
        elif name=="second":fetch_second(100)
        else:raise ValueError(name)
