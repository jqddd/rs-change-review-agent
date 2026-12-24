"""Extend the existing CRC/size verified OSCD and Kuro downloads, without touching closed inputs."""
from geo_sources import *
from sources import get
from pathlib import PurePosixPath

def cities():
    r=DATA/"oscd/labels.zip"
    assert sha(r)=="2e195eaa1b788b99fa93ea8073e3780bc0b763000b0c49dbf70548acf1e5d67d"
    with zipfile.ZipFile(r) as z:
        keys=sorted({PurePosixPath(x).parts[-3] for x in z.namelist() if x.endswith("-cm.tif")})
    assert len(keys)==10 and all(re.fullmatch("[a-z_]+",x) for x in keys)
    return keys
def all_oscd():
    size=512716711
    url="https://partage.imt.fr/index.php/s/gKRaWgRnLMfwMGo/download"
    root=DATA/"oscd"
    arc=Remote(url,size,root,root/"directory")
    todo=[]
    for city in cities():
        group=[]
        for member in arc.index:
            r=re.fullmatch(r".+/"+city+r"/(dates.txt|imgs_[12]_rect/B[\dA]+\.tif|imgs_1/[^/]+_B04\.tif)",member)
            if not r:continue
            out=root/city/("imgs_1_red.tif" if r[1].startswith("imgs_1/") else r[1])
            group.append((member,out))
        assert len(group)==28 and len(set(p for _,p in group))==28,(city,len(group))
        todo.extend(group)
    print("OSCD cities",cities(),len(todo),sum(arc.index[n].compress_size for n,p in todo if not p.exists()),flush=True)
    collect("OSCD test",todo,lambda row:arc.read(*row),3)
    index={str(out.relative_to(root)):dict(crc32=arc.index[n].CRC,source=n,sha256=sha(out)) for n,out in todo}
    (root/"checks.json").write_text(json.dumps(index,indent=1))
def more_kuro():
    info=get("kuro")
    member=next(k for k in info["siblings"] if k["rfilename"]=="test_GRD/shard-00000.tar")
    url="https://huggingface.co/datasets/"+info["id"]+"/resolve/"+info["sha"]+"/"+member["rfilename"]
    root=DATA/"kuro";end=128*2**20
    offsets=list(range(0,end,2**20))
    def loadpart(offset):
        return transfer(url,root/str(offset),member["size"],offset,offset+2**20-1)
    collect("Kuro prefix",offsets,loadpart,2)
    out=root/"prefix128.tar"
    with out.with_suffix(".tmp").open("wb") as f:
        for n in offsets:f.write(loadpart(n).read_bytes())
    out.with_suffix(".tmp").replace(out)
    assert out.stat().st_size==end
    print("Kuro128",sha(out))
if __name__=="__main__":
    if sys.argv[1]=="cities":all_oscd()
    if sys.argv[1]=="kuro":more_kuro()
