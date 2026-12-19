"""Portable M3 replay for Apple Silicon or CPU. Never reads ground truth, never talks to an API."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter
import os
import sys
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")

import cv2
import numpy as np
import torch
from PIL import Image

from scripts.m3_eval.loretta_inputs import BASE,ensure,sha,save,read,LWEIGHT
from scripts.m3_eval.loretta_match import (asset,LoRetta,get_inference_config,load_checkpoint,
                                          image_to_tensor,resize)
from scripts.m3_eval.loretta_geometry import (offset,within,translation_features,author,full_grid_candidate)
from scripts.m3_eval.benefit_infer import BuildingDetector,WEIGHTS,WEIGHT,prepare_tensor

EXAMPLES=BASE/"portable_examples"
def inputs(args):
    origin=None
    if args.before is None and args.after is None:
        info=read(EXAMPLES/"examples.json")[args.demo]
        paths=[EXAMPLES/(args.demo+"_"+s+".png") for s in ("A","B")]
        ensure([sha(p) for p in paths]==info["sha"],"Demo images changed")
        origin=info["case"]
    elif args.before and args.after:
        paths=[args.before,args.after]
    else:raise ValueError("Supply both --before and --after")
    frames=[]
    for path in paths:
        with Image.open(path) as im:
            ensure(im.mode=="RGB" and im.getexif().get(274,1)==1 and not getattr(im,"is_animated",False),
                   "Need single RGB images in the same orientation")
            frames.append(np.array(im))
    a,b=frames
    ensure(a.shape==b.shape and min(a.shape[:2])>=256,"Same grid with at least 256 x 256 pixels required")
    h,w=a.shape[:2]
    x,y=args.xy or ((w-256)//2,(h-256)//2)
    ensure(0<=x<=w-256 and 0<=y<=h-256,"Requested window outside raster")
    return a[y:y+256,x:x+256].copy(),b[y:y+256,x:x+256].copy(),b,x,y,origin

def load_matcher(device):
    if device=="mps":
        ensure(torch.backends.mps.is_available(),"MPS unavailable. Try --device cpu.")
    file=asset()
    model=LoRetta(get_inference_config(enable_amp=False))
    n=load_checkpoint(model,file)
    ensure(n==len(model.state_dict()),"Checkpoint mismatch")
    return model.eval().to(device)

def match(model,device,a,b):
    img=torch.cat([image_to_tensor(Image.fromarray(x),torch.device("cpu"))[0] for x in (a,b)]).to(device)
    batch={"reference_image":img,"sensed_image":img.flip(0)}
    model(batch)
    f=batch["warp_1"].float().cpu().permute(0,2,3,1).numpy()
    q=batch["matchability_1"].float().cpu().numpy()[:,0]
    ensure(np.isfinite(f).all() and np.isfinite(q).all() and q.min()>=0 and q.max()<=1.0001,"Invalid matcher output")
    result=[]
    for flow,confidence in zip(f,q,strict=True):
        d,c=resize(flow,confidence)
        result.append((offset(d,c>=.5),float((c>=.5).mean())))
    return result

class Tiny:
    def __init__(self):
        ensure(sha(WEIGHTS)==WEIGHT,"Unexpected TinyCD checkpoint")
        self.det=BuildingDetector(WEIGHTS,device="cpu")
        self.net=self.det.model.model
        tail=[m for m in self.net._classify.modules() if isinstance(m,torch.nn.Sigmoid)]
        ensure(len(tail)==1 and not self.net.training,"Classifier structure changed")
        self.buf=[]
        self.hook=tail[0].register_forward_pre_hook(lambda m,inp:self.buf.append(inp[0].detach()))

    def logits(self,a,b):
        out=self.net(prepare_tensor([a],self.det),prepare_tensor([b],self.det))
        ensure(len(self.buf)==1,"TinyCD head error")
        z=self.buf.pop()
        ensure(torch.isfinite(z).all() and torch.allclose(z.sigmoid(),out,atol=1.e-6,rtol=0),"Invalid TinyCD logits")
        return z

def load_selector(domain,mode):
    name="global_"+domain+"_"+mode+"_3407"
    meta=read(BASE/"sealed.json")
    expected=next(k for k in meta["models"] if k["name"]==name)
    path=BASE/"models"/(name+".pth")
    ensure(sha(path)==expected["sha256"],"Wrong selector")
    head=torch.load(path,map_location="cpu",weights_only=True)
    keys=author.FEATURE_NAMES if mode=="full" else author.REGISTRATION_FEATURES
    ensure(tuple(head["feature_names"])==keys,"Order changed")
    return head

def choose(model,values):
    keys=tuple(model["feature_names"])
    ensure(tuple(values)==keys and np.isfinite(list(values.values())).all(),"Feature mismatch")
    p=float(author.selector_probability(model,author.feature_matrix([values],keys))[0])
    tau=model["tau"]
    return p,author.choose("selector",{},p,tau if tau is not None else float("inf"))=="estimated"

def mask(logits):
    return (logits[0,0].sigmoid()>.5).byte().cpu().numpy()

@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.manual_seed(3407)
    torch.set_num_threads(args.threads)
    os.environ["RS_NUM_THREADS"]=str(args.threads)
    a,b,parent,x,y,example=inputs(args)
    domain=args.domain or ("levir" if example is not None else "pooled")
    t0=perf_counter()
    net=load_matcher(args.device)
    t1=perf_counter()
    (fw,s),(bw,srev)=match(net,args.device,a,b)
    sec=perf_counter()-t1
    del net
    if args.device=="mps":torch.mps.empty_cache()
    proposal=full_grid_candidate(b,parent,x,y,fw) if within(fw) else None
    why=("insufficient_support" if fw is None else "zero_or_exceeds_limit" if not within(fw) else
         "no_real_margin" if proposal is None else "no_reverse" if bw is None else "ready")
    info=dict(example=example,window_xy=[x,y],size=[256,256],domain=domain,device=args.device,torch=str(torch.__version__),
              checkpoint=LWEIGHT,tinycd=WEIGHT,forward=fw,backward=bw,matched_fraction=s,reverse_matched=srev,
              state=why,load_s=t1-t0,match_s=sec,alignment_verified=False,delivery_authorized=False)
    if args.match_only:
        print(info,flush=True)
        return
    selector=load_selector(domain,args.mode)
    det=Tiny()
    frames={}
    probability=None
    take=False
    try:
        if why=="ready":
            reg,keep=translation_features(fw,bw)
            if args.mode=="full":
                frames["raw"]=det.logits(a,b)
                frames["corrected"]=det.logits(a,proposal)
                task=author.task_features(frames["raw"],frames["corrected"],torch.from_numpy(keep).float()[None,None],.5)
                reg.update(zip(author.TASK_FEATURES,task[0].tolist(),strict=True))
            probability,take=choose(selector,reg)
        chosen="corrected" if take else "raw"
        if not frames:
            frames[chosen]=det.logits(a,proposal if take else b)
    finally:det.hook.remove()
    result=mask(frames[chosen])
    info.update(selector=args.mode,selection=chosen,selector_probability=probability,tau=selector["tau"],
                detector_calls=len(frames),changed_pixels=int(result.sum()),elapsed_s=perf_counter()-t0)
    out=args.output/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False)
    Image.fromarray(a).save(out/"T1.png")
    Image.fromarray(b).save(out/"T2.png")
    if proposal is not None:Image.fromarray(proposal).save(out/"T2_candidate.png")
    for k,v in frames.items():Image.fromarray(mask(v)*255).save(out/("preview_"+k+".png"))
    Image.fromarray(result).save(out/"mask_label.png")
    Image.fromarray(result*255).save(out/"mask_view.png")
    save(out/"result.json",info)
    print(info,flush=True)
    print("Saved",out,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before",type=Path)
    parser.add_argument("--after",type=Path)
    parser.add_argument("--demo",choices=("native","shift10"),default="shift10")
    parser.add_argument("--xy",nargs=2,type=int,metavar=("X","Y"))
    parser.add_argument("--domain",choices=("pooled","levir","s2looking"))
    parser.add_argument("--device",choices=("cpu","mps"),default="cpu",help="LoRetta only. TinyCD and CARGO use CPU.")
    parser.add_argument("--mode",choices=("full","geo"),default="full")
    parser.add_argument("--match-only",action="store_true")
    parser.add_argument("--threads",type=int,choices=range(1,17),default=4)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/mac-m3")
    opt=parser.parse_args()
    if not opt.before and opt.xy:parser.error("The checked demo uses the centre window only")
    run(opt)
