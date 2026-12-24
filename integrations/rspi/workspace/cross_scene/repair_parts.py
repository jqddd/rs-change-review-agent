"""Fill only past, failed ranges while the original bounded transfers continue."""
from fetch_public import *
from sources import get
BLOCK=4194304
def fill(kind):
    if kind=="planner":
        doc=json.loads((D/"planner/index.json").read_text())
        assert doc["sha"]=="50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
        base="https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/"+doc["sha"]+"/"
        name="model.safetensors";folder=D/"planner/weights"
        want="2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"
    elif kind=="burn":
        doc=get(kind);name="hls_burn_scars.tar.gz";folder=D/"data/burn"
        assert doc["id"]=="ibm-nasa-geospatial/hls_burn_scars" and doc["sha"]=="1864285e25010d346a842e4f068b1a1d4248ed6d"
        base="https://huggingface.co/datasets/"+doc["id"]+"/resolve/"+doc["sha"]+"/"
        want="4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6"
    else:raise ValueError(kind)
    item=next(x for x in doc["siblings"] if x["rfilename"]==name)
    assert want==item["lfs"]["sha256"]
    parts=folder/(name+".parts")
    if (folder/name).exists():assert sha(folder/name)==want;return
    done={int(p.name) for p in parts.iterdir() if p.name.isdigit()}
    size=item["size"]
    offsets=[k for k in range(0,max(done)-24*BLOCK,BLOCK) if k not in done]
    print("early gaps",kind,len(offsets),flush=True)
    def getpart(k):
        dst=parts/f"{k:012d}"
        if dst.exists() or dst.with_suffix(".tmp").exists() or dst.with_suffix(".hdr").exists():return
        tmp=folder/"retry-late"/f"{k:012d}"
        transfer(base+name,tmp,size,k,min(k+BLOCK,size)-1,retries=7)
        assert tmp.stat().st_size==min(BLOCK,size-k)
        try:os.link(tmp,dst)
        except FileExistsError:assert sha(tmp)==sha(dst)
        tmp.unlink()
    collect("recover "+kind,offsets,getpart,2)
if __name__=="__main__":
    for kind in sys.argv[1:]:fill(kind)
