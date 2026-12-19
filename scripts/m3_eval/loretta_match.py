"""Official LoRetta, offline and bidirectional. This worker opens image-only files."""
from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import cv2
import numpy as np
from PIL import Image
import torch

from .loretta_inputs import BASE, MATCH, INPUT, VENDOR, LREV, LWEIGHT, PROTOCOL, ensure, read, save, sha

def verify_vendor():
    z=BASE/"vendor/loretta.zip"
    ensure(sha(z)=="4ebfde5ddd36bb190edab6262ed9b9e98b221a262ec547546e694803664d14c0","Unexpected source archive")
    with ZipFile(z) as f:
        paths=[k for k in f.namelist() if k.endswith(".py")]
        for rel in paths:
            ensure(rel.startswith(VENDOR.name+"/") and f.read(rel)==(VENDOR.parent/rel).read_bytes(),"Source changed")
        ensure(len(paths)==len(list(VENDOR.rglob("*.py"))),"Additional code files")
    return sha(z)

ZIP=verify_vendor()
sys.path.insert(0,str(VENDOR/"src"))
from loretta.config import get_inference_config
from loretta.model import LoRetta
from loretta.inference.checkpoint import CHECKPOINT_SHA256, load_checkpoint
from loretta.inference.image import image_to_tensor
from loretta.inference.visualization import save_dense_outputs

def asset():
    ensure(CHECKPOINT_SHA256==LWEIGHT,"Checkpoint revision changed")
    for name in ("verified.pth","hub/loretta.pth","loretta.pth"):
        file=BASE/"vendor"/name
        if file.is_file() and file.stat().st_size==1294961241 and sha(file)==LWEIGHT:
            return file
    raise FileNotFoundError("Verified LoRetta checkpoint is required")

def network():
    ckpt=asset()
    cfg=get_inference_config(enable_amp=True)
    model=LoRetta(cfg)
    n=load_checkpoint(model,ckpt)
    ensure(n==len(model.state_dict()),"Incomplete load")
    print("Official LoRetta tensors",n,"sha256",LWEIGHT,flush=True)
    return model.eval().to('cuda')

def as_tensor(raw):
    return torch.cat([image_to_tensor(Image.fromarray(x),torch.device("cpu"))[0] for x in raw]).to("cuda")

LINE=(np.arange(512,dtype=np.float32)+.5)/256-1
ORIGIN=np.stack(np.meshgrid(LINE,LINE),-1)
SXY=(np.arange(256,dtype=np.float32)+.5)*2-.5
SX,SY=np.meshgrid(SXY,SXY)
X,Y=np.meshgrid(np.arange(256,dtype=np.float32),np.arange(256,dtype=np.float32))

def resize(flow,conf):
    # The author's displacement interpolation is over pixel centres, not corners.
    d=cv2.remap(flow-ORIGIN,SX,SY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*128
    q=cv2.remap(conf,SX,SY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return d,q

def official_check(raw,flow,conf,disp):
    path=BASE/"preview_check"
    path.mkdir(exist_ok=True)
    save_dense_outputs(sensed_image=raw,warp=flow,matchability=conf,reference_size=(256,256),output_dir=path)
    test=cv2.remap(raw,X+disp[...,0],Y+disp[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    with Image.open(path/"dense_registered.png") as im:
        ensure(np.array_equal(test,np.asarray(im)),"Reference warp differs from official demo")

def predict(net,pairs,audit=False):
    ensure(len(pairs)>0 and pairs.ndim==5 and pairs.shape[1:]==(2,256,256,3),"Bad image tensor")
    t0=perf_counter()
    img=as_tensor(pairs.reshape(-1,256,256,3))
    batch={"reference_image":img,"sensed_image":img[torch.arange(len(img),device="cuda")^1]}
    torch.cuda.synchronize()
    t=perf_counter()
    net(batch)
    torch.cuda.synchronize()
    net_time=perf_counter()-t
    warp=batch["warp_1"].float().cpu().permute(0,2,3,1).numpy()
    match=batch["matchability_1"].float().cpu().numpy()[:,0]
    ensure(np.isfinite(warp).all() and np.isfinite(match).all() and match.min()>=0 and match.max()<=1.0001,"Invalid outputs")
    d,q=map(np.stack,zip(*(resize(u,c) for u,c in zip(warp,match,strict=True))))
    if audit: official_check(pairs[0,1],warp[0],match[0],d[0])
    return d.reshape(len(pairs),2,256,256,2),q.reshape(len(pairs),2,256,256),net_time,perf_counter()-t0

def load_tile(tile):
    p=INPUT/(tile["id"]+".npy")
    ensure(sha(p)==tile["sha"],"RGB file changed")
    rgb=np.load(p,allow_pickle=False)
    ensure(rgb.shape==(45,2,256,256,3) and rgb.dtype==np.uint8,"Unexpected input shard")
    return rgb

def probe(net,tiles):
    p=next(t for t in tiles if t['development'])
    rgb=load_tile(p)
    out=[]
    for n in (1,2,3,5):
        try:
            torch.cuda.reset_peak_memory_stats()
            calls=[predict(net,rgb[:n],audit=n==1 and j==0) for j in range(3)]
            flow,conf,*_=calls[-1]
            stats=dict(pairs=n,max_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                       max_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,1),
                       inference_ms_per_pair=round(500*sum(t[2] for t in calls[1:])/n,2),
                       with_io_ms_per_pair=round(500*sum(t[3] for t in calls[1:])/n,2),
                       repeat_diff=float(np.max(np.abs(calls[1][0]-flow))),
                       support=(conf[:,0]>=.5).mean((1,2)).round(3).tolist(),
                       medians=np.median(flow[:,0],axis=(1,2)).round(3).tolist())
            if n==1: ref=flow[0].copy()
            stats["delta_vs_single_median"]=float(np.median(np.abs(ref-flow[0])))
            print(stats,flush=True)
            out.append(stats)
            if stats["max_reserved_mib"]>5700: break
        except torch.cuda.OutOfMemoryError:
            if n==1: raise
            torch.cuda.empty_cache()
            print("Batch exceeds available memory",n,flush=True)
            break
    save(BASE/"probe.json",dict(tests=out,official_pixels_identical=True,checkpoint=LWEIGHT,tile=p["id"],gpu=torch.cuda.get_device_name()))

def process(net,rgb,batch_size):
    flow=np.empty((45,2,256,256,2),dtype=np.float32)
    mask=np.empty((45,2,256,32),dtype=np.uint8)
    conf=np.empty((45,2),np.float32)
    times=[]
    for j in range(0,len(rgb),batch_size):
        sl=slice(j,j+batch_size)
        d,q,seconds,elapsed=predict(net,rgb[sl])
        flow[sl]=d
        mask[sl]=np.packbits(q>=.5,axis=-1)
        conf[sl]=q.mean((-1,-2))
        times.append([len(d),seconds,elapsed])
    return dict(flow=flow,mask=mask,conf=conf),times

@torch.inference_mode()
def main():
    parser=ArgumentParser()
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--batch',type=int,default=1,choices=(1,2,3,5))
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    torch.backends.cudnn.benchmark=False
    start=perf_counter()
    tiles=read(BASE/"pairs.json")["tiles"]
    ensure(len(tiles)==176 and len({t["id"] for t in tiles})==176,"Unexpected input files")
    print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.is_bf16_supported(),flush=True)
    model=network()
    init=perf_counter()-start
    print("Loaded in",round(init,2),"seconds",flush=True)
    if args.probe:
        return probe(model,tiles)
    demo=read(BASE/"probe.json")
    ensure(demo["official_pixels_identical"] and demo["checkpoint"]==LWEIGHT and any(t["pairs"]==args.batch for t in demo["tests"]),"Probe required")
    MATCH.mkdir(exist_ok=True)
    setup=dict(commit=LREV,archive=ZIP,weight=LWEIGHT,protocol=sha(PROTOCOL),rgb=sha(BASE/"pairs.json"),
               input_program=sha(Path(__file__).with_name("loretta_inputs.py")),program=sha(Path(__file__)),
               batch=args.batch,torch=str(torch.__version__),cv=cv2.__version__,numpy=np.__version__,
               cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),gpu_bytes=torch.cuda.get_device_properties(0).total_memory)
    if (MATCH/"setup.json").exists():
        ensure(read(MATCH/"setup.json")==setup,"Match settings changed")
    else: save(MATCH/"setup.json",setup)
    stamp=sha(MATCH/"setup.json")
    times=[];index={}
    torch.cuda.reset_peak_memory_stats()
    for i,tile in enumerate(sorted(tiles,key=lambda t:not t["development"]),1):
        jp=MATCH/(tile["id"]+".json")
        fn=jp.with_suffix(".npz")
        if not jp.exists():
            data,timing=process(model,load_tile(tile),args.batch)
            with fn.with_suffix(".part").open("wb") as f:
                np.savez(f,**data)
            fn.with_suffix(".part").replace(fn)
            save(jp,dict(setup=stamp,source=tile["sha"],content=sha(fn),timing=timing,
                         max_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        d=read(jp)
        ensure(d['setup']==stamp and d["content"]==sha(fn) and d["source"]==tile["sha"],"Corrupt match file")
        times.extend(d['timing'])
        index[tile['id']]=sha(jp)
        if i in (1,2,64,176) or i%5==0:
            print("tiles",i,"of 176, windows",45*i,"time",round(perf_counter()-start,1),"s, net ms/pair",round(sum(u[1] for u in times)*1000/(45*i),2),flush=True)
        if args.limit and i>=args.limit: break
    if len(index)==len(tiles):
        save(MATCH/"index.json",dict(setup=stamp,tiles=index,init_s=init,net_s=sum(u[1] for u in times),pipeline_s=sum(u[2] for u in times)))
        print("Sealed",len(index),"tiles",flush=True)

if __name__=='__main__':
    main()
