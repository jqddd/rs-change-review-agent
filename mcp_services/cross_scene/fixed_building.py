"""Single published TinyCD model, two lossless input sizes, no task routing or access to labels."""
import argparse, asyncio, sys, time, warnings
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from jsonschema import Draft202012Validator
from mcp.server.fastmcp import FastMCP
from rasterio.errors import NotGeoreferencedWarning
from .tasks import D, MAC, Pool, check, close_run, load, mixed_key, pinned, root_for, save, sha, tools, validate, verify
from .arms import LE, CHECKPOINTS
from algorithms.pair_grid.pair_grid import tile_pair, restore_mask
P=D/"specialist"
NAME="tinyfixed"
TILES="rs_tinycd_detect_tiles"
WEIGHT,HASH=CHECKPOINTS[LE]

def array(f):
    with Image.open(f) as im:return np.array(im)
def inputs(entry):
    validate(entry)
    check(set(entry["inputs"])=={"before","after"},"only two RGB observations expected")
    a,b=(Path(entry["inputs"][k]) for k in ("before","after"))
    with Image.open(a) as x,Image.open(b) as y:
        check(x.size==y.size and x.size in ((256,256),(512,512)) and x.mode==y.mode=="RGB","invalid size or mode")
        return a,b,x.width
def inspect_tiles(manifest,a,b,coverage):
    m=load(manifest)
    check(m["size"]==256 and m["valid_pixels"]==512**2 and m["sources"]==[str(a),str(b)],"unexpected tiling")
    check(len(m["tiles"])==4 and {(t["x"],t["y"])for t in m["tiles"]}=={(0,0),(0,256),(256,0),(256,256)},"unexpected positions")
    info=load(coverage)
    check(info["batch"]==m["batch"] and len(info["tiles"])==4 and all(t["status"]=="detected" for t in info["tiles"]),"incomplete prediction")
    keys={t["tile_id"] for t in info["tiles"]}
    check(len(keys)==4 and keys=={t["id"] for t in m["tiles"]},"different tile keys")
    frames={"A":array(a),"B":array(b)}
    expected=np.zeros((512,512),np.uint8)
    pairs=[];files=[manifest,coverage]
    for t in m["tiles"]:
        key=t["id"]
        y,x=t["y"],t["x"]
        check(not t["padded"] and t["w"]==t["h"]==256 and t["valid_pixels"]==256**2,"padded window")
        for k,im in frames.items():
            tile=manifest.parent/(key+"_"+k+".png")
            check(np.array_equal(array(tile),im[y:y+256,x:x+256]),"source pixels changed")
            files.append(tile)
        valid=manifest.parent/(key+"_valid.png")
        check(np.array_equal(array(valid),np.ones((256,256),dtype=np.uint8)),"invalid coverage")
        path=coverage.parent/(key+".png")
        label=array(path)
        check(label.shape==(256,256) and np.isin(label,[0,1]).all(),"invalid tile")
        expected[y:y+256,x:x+256]=label
        pairs.append((key,path));files.extend((valid,path))
    return pairs,expected,files

def check_call(folder,entry,call,restore=False):
    a,b,side=inputs(entry)
    check(call["ok"],str(call.get("error"))[:500])
    check(call["tool"]==(LE if side==256 else TILES),"wrong model")
    args=call["arguments"]
    target=folder/"detector"
    check(args["output_dir"]==str(target),"wrong output folder")
    result=call["result"]
    prov=result["provenance"]
    check(prov["weight_sha256"]==HASH,"weight changed")
    artifacts={r["kind"]:Path(r["path"]) for r in result["artifacts"]}
    hashes={v["path"]:v["sha256"] for v in call["verified_artifacts"]}
    check("run_record" in artifacts and len(artifacts)==len(hashes),"missing run evidence")
    for p in artifacts.values():
        check(p.resolve()==p and p.is_relative_to(target),"artifact outside detector directory")
        pinned(p,hashes[str(p)])
    if side==256:
        check(args==dict(image_before=str(a),image_after=str(b),output_dir=str(target)),"direct inputs changed")
        check(prov.get("device")=="cpu","unexpected inference backend")
        mask=Path(verify(call,dict(task="T01",requirement="standard"),LE)["mask_label"])
    else:
        manifest=folder/"tiles/manifest.json"
        check(args==dict(tile_manifest=str(manifest),output_dir=str(target)) and prov["input_manifest_sha256"]==sha(manifest),"wrong input manifest")
        counts=result["diagnostics"]
        check(counts["detected_tiles"]==4 and not counts["skipped_tiles"],"incomplete tiles")
        coverage=artifacts["prediction_manifest"]
        pairs,expected,files=inspect_tiles(manifest,a,b,coverage)
        check(counts["batch"]==load(manifest)["batch"],"wrong batch")
        for p in files:
            check(p.resolve()==p and p.is_relative_to(folder),"path outside supplement")
            hashes[str(p)]=sha(p)
        mask=folder/"restored.tif"
        if restore:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",NotGeoreferencedWarning)
                restore_mask(manifest,pairs,mask)
        check(np.array_equal(array(mask),expected),"wrong restoration or nodata")
        hashes[str(mask)]=sha(mask)
    y=array(mask)
    check(y.dtype==np.uint8 and y.shape==(side,side) and np.isin(y,[0,1]).all(),"mask grid or encoding")
    check(sha(mask)==hashes[str(mask)],"mask digest")
    validate(entry)
    return dict(side=side,tool=call["tool"],windows=(side//256)**2,seconds=call["elapsed_seconds"],mask=str(mask),
        weight=HASH,files=hashes,manifest=sha(folder/"invocations.json"),positives=int(y.sum()))

def one(pool,folder,entry):
    a,b,side=inputs(entry)
    bridge=pool.bridge(folder)
    if side==512:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",NotGeoreferencedWarning)
            manifest=tile_pair(a,b,folder/"tiles",size=256,pixel_aligned=True)
        tool=TILES;params=dict(tile_manifest=str(manifest))
    else:
        tool=LE;params=dict(image_before=str(a),image_after=str(b))
    params["output_dir"]=str(folder/"detector")
    Draft202012Validator(bridge.tools[tool]["input_schema"]).validate(params)
    call=bridge.invoke(tool,params)
    return check_call(folder,entry,call,True)

def catalogue(cfg):
    entries={}
    for arm in ("mixedlocal","nextagent"):
        items=load(pinned(D/f"protocol/{arm}.entries.json",cfg["entries"][arm]))
        order=sorted(items,key=mixed_key)
        check(order==cfg["order"][arm] and not (entries.keys() & items.keys()),"shared keys or wrong order")
        for key in order:entries[key]=(arm,items[key])
    check(len(entries)==cfg["count"]==1559,"scope drift")
    return entries
async def execute(batch,seal):
    cfg,root,receipt=root_for(NAME,batch,seal,"panels")
    check(cfg["weight"]==HASH,"unregistered checkpoint")
    pinned(MAC/WEIGHT,HASH)
    items=catalogue(cfg)
    services,catalog=tools()
    check({catalog[t]["server"] for t in (TILES,LE)}=={"tinycd"},"wrong MCP service")
    work=root/"services";work.mkdir()
    pool=Pool(work,services,catalog)
    records={};sizes=Counter();windows=Counter()
    start=time.monotonic()
    try:
        for i,(key,(arm,e)) in enumerate(items.items(),1):
            item=await asyncio.to_thread(one,pool,root/"fixed"/key,e)
            row=dict(id=key,cohort=arm,**item)
            sizes[arm+"_"+str(item["side"])]+=1
            windows[arm]+=item["windows"]
            p=root/"records"/(key+".json")
            save(p,row);records[key]=sha(p)
            save(root/"decisions"/(key+".json"),dict(id=key,cohort=arm,record=records[key]))
            if i%40==0 or i in (1,593,594,len(items)):
                print("TinyCD",i,len(items),arm,"windows",sum(windows.values()),file=sys.stderr,flush=True)
    finally:await pool.stop()
    check(list(items)==list(records) and dict(sizes)==cfg["sizes"] and dict(windows)==cfg["windows"],"unexpected completed sample")
    check((services,catalog)==tools(),"service drift")
    pinned(MAC/WEIGHT,HASH)
    return close_run(receipt,root,records,dict(mode="single",weight=HASH,sizes=dict(sizes),windows=dict(windows),seconds=time.monotonic()-start))
def build(info):
    server=FastMCP("rs_cross_scene_workbench")
    gate=asyncio.Lock()
    @server.tool()
    async def run_monitoring_panel(batch:str,experiment:str)->dict:
        """Run only the registered TinyCD comparator on the two public mixed RGB queues."""
        async with gate:
            check(experiment==NAME,"unexpected mode")
            return await execute(batch,info["monitoring"][NAME])
    return server
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--sha256",required=True)
    info=load(pinned(P/"release.json",cli.parse_args().sha256))
    pinned(D/"paired/release.json",info["previous"])
    for path,h in info["files"].items():pinned(Path(path),h)
    build(info).run(transport="stdio")
