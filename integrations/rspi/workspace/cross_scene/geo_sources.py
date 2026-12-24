"""Public STAC metadata, published archive indexes and geographically separate input validation sets."""
from sample_data import *
G=DATA/"geo"
PUB=D.parents[1]/"m3-mac-test-20261221/downloads"
def catalog():
    from urllib.parse import urlencode
    locations=[
      ("slides_pre","11.73,44.19,11.76,44.22","2023-04-01","2023-05-15"),
      ("slides_post","11.73,44.19,11.76,44.22","2023-05-18","2023-07-15"),
      ("burn_pre","-120.43,39.95,-120.41,39.97","2021-06-01","2021-07-12"),
      ("burn_post","-120.43,39.95,-120.41,39.97","2021-10-05","2021-11-15"),
    ]
    jobs={}
    for key,box,start,end in locations:
        jobs[key]="https://earth-search.aws.element84.com/v1/search?"+urlencode(dict(
             collections="sentinel-2-l2a",bbox=box,datetime=f"{start}T00:00:00Z/{end}T23:59:59Z",limit=20))
    for k,day in enumerate(["2014-10-30","2014-11-11","2015-02-03"]):
        jobs["s1_"+str(k)]="https://api.daac.asf.alaska.edu/services/search/param?"+urlencode({
            "platform":"Sentinel-1","processingLevel":"GRD_HD","intersectsWith":"POINT(-1.29 41.8)",
            "start":day+"T00:00:00Z","end":day+"T23:59:59Z","output":"geojson"})
    for i,uid in enumerate(["28ed917b-2331-541b-ae57-dc1ddbbaaab9","a3d0834a-8c0c-5841-9c39-631dd2d01c59","8b732d4c-1109-5c85-aa91-7a534313391b"]):
        jobs["s1_info_"+str(i)]="https://catalogue.dataspace.copernicus.eu/odata/v1/Products("+uid+")?$expand=Attributes"
    jobs.update(
       oscd="https://rcdaudt.github.io/oscd/",
       oscd_all="https://zenodo.org/api/records/98848",
       kmeta="https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset/resolve/6c04bdb6cab5018638778963cbeff8e1a4de1963/README.md",
       cal="https://sites.google.com/view/luppino/data",
       hsi="https://data.neonscience.org/api/v0/products/DP3.30006.001",
       dem="https://earth-search.aws.element84.com/v1/collections/cop-dem-glo-30/items/Copernicus_DSM_COG_10_N44_00_E011_00_DEM")
    def run(name):
        p=transfer(jobs[name],G/(name+".txt"),retries=2)
        print(name,p.stat().st_size,flush=True)
    collect("geo",jobs,run,3)

class Tail:
    def seekable(self):return True
    def __init__(self,path,size):
        self.f=io.BytesIO(path.read_bytes());self.base=size-path.stat().st_size
    def seek(self,off,whence=0):self.f.seek(off-self.base if whence==0 else off,whence);return self.tell()
    def tell(self):return self.base+self.f.tell()
    def read(self,n=-1):return self.f.read(n)
def pair_index(domain):
    if domain=="s2":
        url="https://drive.usercontent.google.com/download?id=1YAUrUp3QtZ6VMM1nSuqOjveIVO9ADOY1&export=download&confirm=t"
        size=10959772884
    else:
        url="https://huggingface.co/datasets/Csc722Sp26Group1/CSC722_SP26_GROUP1_CHANGE_DETECTION/resolve/18511f746b3c7fb11ad077077da17f9c1a1ac278/WHU-CD256.zip"
        size=1914275276
    p=PUB/(domain+".bin")
    with zipfile.ZipFile(Tail(p,size)) as z:
        infos={m.filename:m for m in z.infolist()}
        splits={}
        for k in ("train","val","test"):
            if domain=="whu":
                keys={Path(t).stem for t in z.read("WHU-CD256/list/"+k+".txt").decode('utf-8-sig').split()}
                folder="WHU-CD256";roles=("A","B","label")
            else:
                folder=f"S2Looking/{k}";roles=("Image1","Image2","label")
                keys={Path(f).stem for f in infos if f.startswith(folder+"/Image1/") and f.endswith(".png")}
            if not keys:raise ValueError(folder)
            splits[k]={a:tuple(infos[f"{folder}/{q}/{a}.png"] for q in roles) for a in keys}
    if (splits["test"].keys()&splits["val"].keys()) or (splits["test"].keys()&splits["train"].keys()):
        raise ValueError("test overlap")
    return url,size,splits
def reference(domain):
    import bisect
    url,size,s=pair_index(domain)
    keys=choose(s["val"],domain+"-reference",24 if domain=="s2" else 192)
    root=DATA/(domain+"_ref")
    root.mkdir(exist_ok=True,parents=True)
    blocks={int(v.stem):v for v in (PUB/"whu_parts").glob("*.part")} if domain=="whu" else {}
    offsets=sorted(blocks)
    labels=[]
    def fetch(pair):
        k,i=pair
        item=s["val"][k][i]
        p=root/(k+f"-{i}.raw")
        a=item.header_offset
        if not p.exists():
            b=a+item.compress_size+400
            blockno=bisect.bisect_right(offsets,a)-1
            v=offsets[blockno] if blockno>=0 else None
            if a>=size-(PUB/(domain+".bin")).stat().st_size:
                buf=(PUB/(domain+".bin")).read_bytes()[a-size+(PUB/(domain+".bin")).stat().st_size:]
            elif v is not None and blocks[v].stat().st_size+v>b:
                buf=blocks[v].read_bytes()[a-v:]
            else:
                block=root/f"range{a}"
                transfer(url,block,size,a,b)
                buf=block.read_bytes()
            p.write_bytes(extract(buf,item))
            (root/f"range{a}").unlink(missing_ok=True)
        if zlib.crc32(p.read_bytes())!=item.CRC:raise ValueError("CRC")
    collect(domain,[(k,i) for k in keys for i in (0,1,2)],fetch,3)
    print("Independent validation pairs",len(keys))
def oscd():
    size=512716711
    url="https://partage.imt.fr/index.php/s/gKRaWgRnLMfwMGo/download"
    root=DATA/"oscd"
    tail=transfer(url,root/"directory",size,size-2**19,size-1)
    arc=Remote(url,size,root,tail)
    cities=["beirut","brasilia","dubai","saclay_w","chongqing","montpellier","norcia","rio","milano","lasvegas"]
    selected=choose(cities,"oscd",3)
    todo=[]
    for name,inf in arc.index.items():
        m=re.fullmatch(r".+/([a-z_]+)/(imgs_[12]_rect/|)(B[\dA]+\.tif|dates.txt)",name)
        if m and m[1] in selected:
            path=root/m[1]/(m[2]+m[3])
            todo.append((name,path))
    print(selected,len(todo),flush=True)
    if len(todo)<78:raise ValueError("OSCD")
    collect("OSCD",todo,lambda v:arc.read(*v),3)
if __name__=="__main__":
    failures=[]
    for k in sys.argv[1:]:
        try:
            if k=="catalog":catalog()
            elif k=="oscd":oscd()
            elif k in ("whu","s2"):reference(k)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failures.append(k)
    if failures:sys.exit(str(failures))
