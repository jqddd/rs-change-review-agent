"""Download a small preselected public panel with remote and local integrity checks."""
from sources import *
import zipfile,io,zlib,struct,heapq
def choose(names,tag,n):
    return sorted(names,key=lambda k:hashlib.sha256(("RSPi/public-v1/"+tag+"/"+str(k)).encode()).digest())[:n]
def git(k,repo,rev,pattern,ids=None):
    rows=[r for r in get(k)["tree"] if r["type"]=="blob" and re.fullmatch(pattern,r["path"])]
    if ids:
        rows=[v for v in rows if Path(v["path"]).stem in ids]
    if not rows:raise ValueError("no samples "+k)
    def pull(r):
        path=r["path"]
        if ".." in path or not 0<r["size"]<3_000_000:raise ValueError(path)
        url=f"https://raw.githubusercontent.com/{repo}/{rev}/{path}"
        dst=transfer(url,DATA/k/path,r["size"])
        if hashlib.sha1(f"blob {r['size']}\0".encode()+dst.read_bytes()).hexdigest()!=r['sha']:
            raise ValueError(dst.name)
    collect(k,rows,pull,3)
def road():
    g={r:set() for r in ("T1","T2","Label")}
    for i in get("road")["tree"]:
        m=re.fullmatch(r'dataset_samples/(T1|T2|Label)/(\d+)\.tif',i['path'])
        if m:g[m[1]].add(m[2])
    keys=sorted(set.intersection(*g.values())-{"4723","4732"})
    if len(keys)!=25:raise ValueError(f"road count {len(keys)}")
    git("road","AeroVILab-AHU/RB-SCD","main",r"dataset_samples/(T1|T2|Label)/\d+\.tif",keys)
def forest():
    rows=[r for r in get("forest") if re.fullmatch(r"images/test/(A|B|label)/test[_-][0-9]+\.png",r["path"])]
    assert len(rows)==249
    def download(r):
        p=r["path"]
        url="https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees/resolve/60a648583f839778ad32a51df232eb62c5b218ef/"+p
        dst=transfer(url,DATA/"forest"/p,r["size"])
        if "lfs" in r:assert sha(dst)==r["lfs"]["oid"]
        else:assert hashlib.sha1(f"blob {r['size']}\0".encode()+dst.read_bytes()).hexdigest()==r["oid"]
    ordered=choose({Path(r['path']).name for r in rows},"forest",83)
    collect("JL1",sorted(rows,key=lambda r:ordered.index(Path(r["path"]).name)),download,3)
def background():
    git("pyxccd","Remote-Sensing-of-Land-Resource-Lab/pyxccd","80881ce265ef4f2cff7c58217223ea6ca2caac04",r"tests/resources/spectral_336_3980_(obs|breaks)\.csv|tutorials/datasets/(3_crop_sentinel2|1_hls_sc)\.csv")
    git("irg","yulisun/IRG-McS","eec2afce73d9da749034354b7522c69c82c0404a",r"datasets/Italy_(1|2|gt)\.bmp")
def kuro():
    info=get("kuro")
    r=next(v for v in info['siblings'] if v['rfilename']=="test_GRD/shard-00000.tar")
    url="https://huggingface.co/datasets/"+info["id"]+"/resolve/"+info["sha"]+"/"+r["rfilename"]
    dest=DATA/"kuro"/"prefix.tar"
    if not dest.is_file():
        offsets=list(range(0,16777216,1048576))
        def part(start):transfer(url,dest.parent/str(start),r["size"],start,start+1048575)
        collect("kuro",offsets,part,3)
        with dest.open("wb") as f:
            for n in offsets:f.write((dest.parent/str(n)).read_bytes())
    print("Kuro prefix",sha(dest),flush=True)
def extract(head,info):
    _,_,flag,method,_,_,_,_,_,n,m=struct.unpack_from('<4s5H3I2H',head)
    assert head[:4]==b'PK\x03\x04' and not flag&1 and method==info.compress_type
    assert head[30:30+n].decode("utf8" if flag&2048 else "cp437")==info.filename
    data=head[30+n+m:30+n+m+info.compress_size]
    assert len(data)==info.compress_size
    if method==8:data=zlib.decompress(data,-15)
    else:assert method==0
    assert len(data)==info.file_size and zlib.crc32(data)==info.CRC
    return data
class Remote:
    def __init__(self,url,size,folder,tail):
        self.url=url;self.size=size;self.folder=folder
        self.base=size-tail.stat().st_size
        self.tail=tail
        with zipfile.ZipFile(tail) as z:self.index={f.filename:f for f in z.infolist()}
    def read(self,member,target):
        info=self.index[member]
        a=info.header_offset+self.base
        assert 0<a<self.size and 0<info.file_size<17_000_000
        if not target.exists():
            if a>=self.base:block=self.tail.read_bytes()[a-self.base:]
            else:
                p=self.folder/("range-%d"%a)
                transfer(self.url,p,self.size,a,min(self.size-1,a+info.compress_size+768))
                block=p.read_bytes()
            data=extract(block,info)
            target.parent.mkdir(exist_ok=True,parents=True)
            target.write_bytes(data)
            if a<self.base:p.unlink(missing_ok=True)
        data=target.read_bytes()
        if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:raise ValueError("CRC "+member)
        return data
def second():
    root=DATA/"second"
    url="https://zenodo.org/api/records/15479555/files/SECOND.zip/content"
    size=3837645776
    tail=transfer(url,root/"directory",size,size-2**22,size-1)
    arc=Remote(url,size,root,tail)
    groups={k:{Path(v).stem for v in arc.read(f"SECOND/{k}.txt",root/f"{k}.txt").decode("utf8").split()} for k in ("train","test")}
    assert not (groups["train"]&groups["test"])
    ids=choose(groups["test"],"SECOND",20)
    tasks=[(key,role) for key in ids for role in ("T1","T2","GT_CD","GT_T1","GT_T2")]
    def pull(pair):
        k,role=pair
        assert re.fullmatch(r"\d+",k)
        arc.read(f"SECOND/test/{role}/{k}.png",root/role/(k+".png"))
    collect("second",tasks,pull,2)
if __name__=="__main__":
    jobs={"forest":forest,"road":road,"kuro":kuro,"background":background,"second":second}
    fails=[]
    for k in sys.argv[1:]:
        try:jobs[k]()
        except Exception as e:
            import traceback
            traceback.print_exc()
            fails.append(k)
    if fails:sys.exit(str(fails))
