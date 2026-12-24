"""Fixed public dataset manifests only. No local credentials or subject imagery are transmitted."""
from fetch_public import *
S=D.parent/"source"
DATA=D/"data"
BASE="https://huggingface.co/api/datasets/"
api={
"dsifn":BASE+"EVER-Z/torchange_dsifn-cd/revision/5778c47e62fe767ad7c8b186871b0773f244bdc5?blobs=true",
"sysu":BASE+"ericyu/SYSU_CD/revision/fa1aa2f7a050b015a03417b2ac45c34506c031b8?blobs=true",
"clcd":BASE+"ericyu/CLCD_Cropped_256/revision/be19071d5be3919f995dd903c7ff90ec6872c9d8?blobs=true",
"forest":BASE+"JimmyBrocko/JL1-CD-Trees/tree/60a648583f839778ad32a51df232eb62c5b218ef/images/test?recursive=true&limit=1000",
"kuro":BASE+"orion-ai-lab/Kuro-Siwo-Webdataset/revision/6c04bdb6cab5018638778963cbeff8e1a4de1963?blobs=true",
"burn":BASE+"ibm-nasa-geospatial/hls_burn_scars?blobs=true",
"xview":BASE+"EVER-Z/torchange_xView2?blobs=true",
"pyxccd":"https://api.github.com/repos/Remote-Sensing-of-Land-Resource-Lab/pyxccd/git/trees/80881ce265ef4f2cff7c58217223ea6ca2caac04?recursive=1",
"road":"https://api.github.com/repos/AeroVILab-AHU/RB-SCD/git/trees/5c10492c426912c2b3cf022282bc11a68918f061?recursive=1",
"point":"https://api.figshare.com/v2/articles/31745005",
"slide":"https://zenodo.org/api/records/17853584",
"forestchat":"https://api.github.com/repos/JamesBrockUoB/ForestChat/git/trees/main?recursive=1",
"irg":"https://api.github.com/repos/yulisun/IRG-McS/git/trees/eec2afce73d9da749034354b7522c69c82c0404a?recursive=1",
}
def index(k):return DATA/"info"/(k+".json")
def get(k):return json.loads(index(k).read_text())
def read(k):
    transfer(api[k],index(k),retries=2)
    show(k)
def show(k):
    r=get(k)
    if k=="point":print(k,[(j['name'],j['size']) for j in r["files"]][:5]);return
    if k=="slide":print(k,list(r['files'])[:3]);return
    if k=="forest":print(k,len(r));return
    if 'tree' in r:
        matches=[v["path"] for v in r["tree"] if 'dataset_samples' in v["path"] or v["path"].endswith((".zip",".tif",".mat",".tar.gz",".csv"))]
        print(k,len(matches),matches[:5]);return
    print(k,r["sha"],[(v['rfilename'],v['size']) for v in r['siblings'] if "test" in v["rfilename"] or "burn" in v['rfilename']][:5])
def linked(k,infix,checksum=None,step=2097152):
    info=get(k)
    matches=[v for v in info["siblings"] if infix in v["rfilename"]]
    if len(matches)!=1:raise ValueError(infix)
    entry=matches[0]
    url="https://huggingface.co/datasets/"+info["id"]+"/resolve/"+info["sha"]+"/"+entry["rfilename"]
    f=Path(entry["rfilename"]).name
    if checksum is None:checksum=entry["lfs"]["sha256"]
    if checksum!=entry['lfs']['sha256']:raise ValueError('Pinned contents changed')
    whole(url,DATA/k/f,entry['size'],checksum,workers=3,step=step)
def fetch(k):
    return linked(k,*{
    "dsifn":("test-00000-of-00001.parquet","a6b05b19d9e3a166d8161951c9d43d63e5a3b282c0ad65349916a477b672c31f"),
    "sysu":("test-00000-of-00003-64a36a60d556358d.parquet","1e60d11416b5b6824881e227de69ecb9b79a3b2474c7472240dedb7d5c121617"),
    "clcd":("test-00000-of-00001-16b08e795600127a.parquet","0f859bd7fea302ae03d28fd94894ee6c15ee0049131b207543dc6b9f8748cfda"),
    "xview":("test-00000-of-00006.parquet","c3a09be474867b42751860a19539dc0c2572a4aa9e97f3c414a704054307d78c"),
    "burn":("hls_burn_scars.tar.gz","4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6")
    }[k])
if __name__=="__main__":
    if sys.argv[1]=='info':collect("data source metadata",sys.argv[2:] or list(api),read,4)
    else:
        for k in sys.argv[1:]:fetch(k)
