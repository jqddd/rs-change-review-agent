"""RSPi companion for paired evaluation of the registered native-grid Scene C release.

One private SceneTransport is reused inside a batch; every pair still gets its own
SceneSession and its own M1, M2, detector, M6, M7 and publication receipts.
The collector never opens labels and accepts no paths from the MCP caller.
"""
from __future__ import annotations
import argparse, asyncio, copy, hashlib, io, json, os, tempfile, time, zipfile
from dataclasses import asdict, replace
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image
from mcp.server.fastmcp import FastMCP
from agent_framework.scene_session import SceneSession, _json, _pinned
from agent_framework.scene_geometry import bind_file
from agent_framework.scene_transport import SceneTransport, verify_service_pins
from agent_framework.scene_detector import _receipt_path, _payload
from agent_framework.scene_runtime import _load_job, _validate_job
from scripts.scene_c_prepare import _approved_json, _file_hash
from .web_jobs import WebJobs

def check(ok, text):
    if not ok:
        raise ValueError(text)

def filepin(p, expected):
    check(p.is_file() and _file_hash(p)==expected, "file approval mismatch: "+p.name)
    return p

def save(path, data):
    target = path.with_suffix(".part")
    target.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n")
    target.replace(path)

def packed_json(data):
    return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()

def digest(b):
    return hashlib.sha256(b).hexdigest()

def probability(path):
    p=np.load(path,allow_pickle=False)
    check(p.shape==(256,256) and p.dtype==np.float32 and np.isfinite(p).all()
          and p.min()>=0 and p.max()<=1,"invalid probability tensor")
    return p

def call_items(obj):
    return [{"stage":c["stage"],"service":c["service"],"tool":c["tool"],
             "success":c["success"],"ms":c["elapsed_ms"]} for c in obj._calls]

class StudySession(SceneSession):
    """Split after the actual first prediction, before M6. Never change a delivered mask."""
    async def _detect(self,work,*,backend):
        reply=await super()._detect(work,backend=backend)
        check(self._stage=="detected" and backend=="tinycd","expected TinyCD")
        self.original_work=work
        self.preview=copy.copy(self)
        for key in ("_calls","_actions","_small_regions"):
            setattr(self.preview,key,copy.deepcopy(getattr(self,key)))
        self.preview._lock=asyncio.Lock()
        self.preview._work=self._work.parent/"review-arm"
        self.preview._work.mkdir()
        return reply

    async def second(self, weight, pin):
        alt=self.preview
        alt._check_mask()
        path=alt._work/"second"
        path.mkdir()
        filepin(weight,pin)
        a={"image_before":str(alt._pair.before.path),"image_after":str(alt._pair.after.path),
           "output_dir":str(path)}
        res=_payload(await alt._invoke("snunet","rs_snunet_c16_detect_buildings",a))
        raw,changed=_receipt_path(res,tinycd=True,arguments=a,checkpoint_sha256=pin)
        check(raw.is_relative_to(path),"secondary raw output outside private job")
        q=probability(raw.with_name("probability.npy"))
        with Image.open(raw) as im:
            mask=np.array(im)
        check(int(mask.sum())==changed and not np.any(((q>.5)!=mask)&(np.abs(q-.5)>1e-6)),
              "secondary mask mismatch")
        alt._check_mask()
        filepin(weight,pin)
        return q,mask

    async def finish_mean(self,p,q,pin):
        alt=self.preview
        alt._check_mask()
        prev=alt._mask
        fused=((p+q) > 1.0).astype(np.uint8)
        dest=alt._work/"average.png"
        Image.fromarray(fused).save(dest)
        alt._mask=bind_file(dest)
        alt._scope=replace(alt._scope,mask_id=alt._mask.sha256)
        alt._candidate_receipt=bind_file(_json(alt._work/"consensus.json",{
            "scope":asdict(alt._scope),"first_mask":prev.sha256,"first_receipt":alt._candidate_receipt.sha256,
            "primary":alt._checkpoint_sha256,"secondary":pin,
            "action":"mean of two class probabilities > 0.5","before":alt._pair.before.sha256,
            "after":alt._pair.after.sha256,"soft":[digest(v.tobytes()) for v in (p,q)]}))
        alt._backend="tinycd+snunet_c16"
        review=await alt.act("review")
        if review.get("outcome")!="incomplete":
            return review,fused
        final=await alt.act("statistics",questions={"building":["pixels","regions"]})
        return final,fused

def final_mask(session,reply):
    check(reply.get("public_delivery") is True and reply["outcome"]=="estimate","unexpected publication")
    out=session._work/"customer-delivery"
    rep=json.loads((out/"report.json").read_text())
    for name in ("mask","support","overlay"):
        filepin(out/(name+".png"),rep[name]["sha256"])
    with Image.open(out/"mask.png") as im:
        m=np.array(im)
    check(m.shape==(256,256) and np.isin(m,[0,1]).all() and int(m.sum())==rep["changed_pixels"]
          and rep["valid_pixels"]==65536 and rep["geometry_verified"] is False,"invalid published mask")
    return m,dict(mask_sha256=rep["mask"]["sha256"],pixels=rep["changed_pixels"],
                  regions=rep["region_count"],report_sha256=_file_hash(out/"report.json"))

class Study:
    def __init__(self,path,pin):
        self.cfg=_approved_json(path,pin,"paired study")
        self.root=Path(self.cfg["output"]).resolve(strict=True)
        self.cfg_pin=pin
        web=self.cfg["web"]
        self.web=WebJobs(Path(web["path"]),web["sha256"])
        w=_approved_json(Path(web["path"]),web["sha256"],"workbench")
        self.project=Path(w["project_root"]).resolve(strict=True)
        template=w["approved_jobs"][0]
        self.template=_load_job(template["path"],template["sha256"])
        _validate_job(copy.deepcopy(self.template))
        self.services=copy.deepcopy(self.template["services"])
        check(set(self.services)=={"scene_review","tinycd"} and set(self.template["backends"])=={"tinycd"},
              "expected active native-grid workbench")
        for name in ("tinycd","snunet"):
            self.services[name]=self.cfg["detectors"][name]
            verify_service_pins(self.services[name])
        for item in self.services.values():
            check(not any("alignment" in t or "registration" in t for t in item["tools"]),"unexpected tool")
        self.expert=Path(self.cfg["snunet"]["path"])
        self.e_pin=self.cfg["snunet"]["sha256"]
        filepin(self.expert,self.e_pin)
        self.archives={}
        self.transport=None
        self.lock=asyncio.Lock()
        self.actor=None
        self.directory=None

    def source_pair(self,split,n):
        info=self.cfg["archives"][split]
        if split not in self.archives:
            self.archives[split]=zipfile.ZipFile(filepin(Path(info["path"]),info["sha256"]))
        z=self.archives[split]
        blobs=[z.read(f"{side}/{split}_{n}.png") for side in ("A","B")]
        images=[Image.open(io.BytesIO(b)) for b in blobs]
        check(all(im.mode=="RGB" and im.size==(1024,1024) for im in images),"invalid native pair")
        return images,[digest(b) for b in blobs]

    async def _owner(self, ready):
        # All nested service lifetimes are owned by this single task.
        try:
            async with SceneTransport(self.services,work=self.directory) as inv:
                self.invoke=inv
                (self.directory/"job").mkdir()
                ready.set_result(True)
                await self.stop.wait()
        except BaseException as ex:
            if not ready.done(): ready.set_exception(ex)
            raise

    async def ensure(self):
        if self.actor is not None:
            if self.actor.done(): self.actor.result()
            return
        pool=self.root/"transport"
        pool.mkdir(exist_ok=True)
        self.directory=Path(tempfile.mkdtemp(dir=pool,prefix="batch-"))
        self.stop=asyncio.Event()
        ready=asyncio.get_running_loop().create_future()
        self.actor=asyncio.create_task(self._owner(ready))
        await ready

    async def close(self):
        if self.actor is not None:
            self.stop.set()
            await self.actor
        for z in self.archives.values():z.close()
        await self.web.close()

    async def first(self,split,n,i,images,hashes,base):
        y,x=divmod(i,4);x*=256;y*=256
        case=f"{split}_{n:03d}_{i:02d}"
        folder=base/case;folder.mkdir()
        inputs=[]
        for k,im in enumerate(images):
            p=folder/f"T{k+1}.png"
            im.crop((x,y,x+256,y+256)).save(p)
            inputs.append(p)
        meta={"archive":self.cfg["archives"][split]["sha256"],"members":hashes,
              "split":split,"number":n,"xywh":[x,y,256,256]}
        identity=dict(id=case,before_sha256=_file_hash(inputs[0]),after_sha256=_file_hash(inputs[1]),
                      manifest_sha256=digest(packed_json(meta)),intent="estimate_allowed",declared_source="levir",
                      target=[0,0,256,256])
        req=dict(identity,before=str(inputs[0]),after=str(inputs[1]))
        reg=dict(identity,source="levir",source_conflict=False,same_parent=True,temporal_pair=True,
                 published_grid_comparable=True,scope="public benchmark",manifest=meta)
        # The public archive authorizes only these crops; no inherited example identity.
        session=StudySession(self.invoke,request=req,registration=reg,backends=self.template["backends"],
                             work=folder/"base",web_mode="quick",assist_statistics=True)
        t=time.perf_counter()
        reply=await session.run_fixed()
        row=dict(case=case,slot=i,identity=identity,meta=meta,primary_ms=1000*(time.perf_counter()-t),
                 first=call_items(session),reason=reply.get("reason"),outcome=reply["outcome"])
        if reply["outcome"]=="diagnosis":
            return row,None,None,None
        m,src=final_mask(session,reply)
        det=json.loads((session.original_work/"detector-receipt.json").read_text())
        p=probability(Path(det["raw_mask"]).with_name("probability.npy"))
        check(np.array_equal(p>.5,m),"base probability does not reproduce the approved binary label")
        row.update(primary=src)
        return row,session,p,m

    async def add_review(self, row, session, p):
        t=time.perf_counter()
        q,sn=await session.second(self.expert,self.e_pin)
        reply,merged=await session.finish_mean(p,q,self.e_pin)
        row.update(secondary_ms=1000*(time.perf_counter()-t),second=call_items(session.preview)[3:],
                   secondary_reason=reply.get("reason"))
        if reply["outcome"]=="diagnosis":
            row["fallback"]=True
            return q,sn,(p>.5).astype("uint8")
        m,src=final_mask(session.preview,reply)
        check(np.array_equal(m,merged),"published consensus differs from candidate")
        row.update(secondary=src)
        return q,sn,m

    async def parent(self,split,n):
        check(split in self.cfg["archives"] and type(n) is int and 1<=n<=self.cfg["archives"][split]["count"],
              "unregistered source")
        out=self.root/"pairs"/split
        out.mkdir(exist_ok=True,parents=True)
        record=out/f"{n:03d}.json"
        data=out/f"{n:03d}.npz"
        if record.exists():
            prev=json.loads(record.read_text())
            check(prev["config"]==self.cfg_pin, "changed collection configuration")
            filepin(data,prev["npz"])
            return dict(state="cached",split=split,number=n,accepted=prev["accepted"])
        await self.ensure()
        images,raw=self.source_pair(split,n)
        t=time.perf_counter()
        details=[]
        fields={k:np.zeros((16,256,256),dt) for k,dt in [
            ("primary","float32"),("secondary","float32"),("sn_mask","uint8"),("final","uint8")]}
        eligible=np.zeros(16,bool)
        for i in range(16):
            with tempfile.TemporaryDirectory(dir=self.directory/"job",prefix=f"{split}_{n}_") as tmp:
                row,session,p,m=await self.first(split,n,i,images,raw,Path(tmp))
                if session is not None:
                    eligible[i]=True
                    q,sn,merged=await self.add_review(row,session,p)
                    for k,v in zip(fields,(p,q,sn,merged),strict=True): fields[k][i]=v
                details.append(row)
        tmpfile=data.with_suffix(".temp")
        with tmpfile.open("wb") as f:
            np.savez(f,ok=eligible,**fields)
        tmpfile.replace(data)
        summary=dict(state="collected",split=split,number=n,accepted=int(eligible.sum()),
                     seconds=round(time.perf_counter()-t,3))
        save(record,dict(**summary,config=self.cfg_pin,transport=self.directory.name,
                         npz=_file_hash(data),cases=details))
        return summary

    async def live(self, n, method, budget, batch, memory_pin=""):
        """Real capped run: no previous arm outputs and no label files are read."""
        from .review_policy import choose, features, METHODS
        import re
        check(type(n) is int and 1 <= n <= self.cfg["archives"]["test"]["count"],"invalid scene")
        check(method in {"fixed","uncertain","area","history","knn","uniform","promotion"},"unsupported policy")
        check(type(budget) is int and budget in (1,2,4,8),"unsupported cap")
        check(re.fullmatch("[a-f0-9]{16}",batch) is not None,"invalid run id")
        output=self.root/"live"/batch
        output.mkdir(mode=0o700,parents=True,exist_ok=True)
        dst=output/f"{n:03d}-{method}-{budget}.json"
        check(not dst.exists(), "one run per policy and scene within a batch")
        library=None
        if method in {"fixed","history","knn","promotion"}:
            reference=filepin(self.root/"library.json",memory_pin)
            library=json.loads(reference.read_text())["sizes"]["64"]
        await self.ensure()
        start=time.perf_counter()
        images,raw=self.source_pair("test",n)
        records=[]; sessions={}; predictions={}
        X=np.zeros((1,16,len(METHODS)),dtype="float64")
        ok=np.zeros((1,16),bool)
        with tempfile.TemporaryDirectory(dir=self.directory/"job",prefix=f"live_{n}_") as tmp:
            for i in range(16):
                r,s,p,m=await self.first("test",n,i,images,raw,Path(tmp))
                records.append(r)
                if s is None:
                    continue
                X[0,i]=features(p)
                ok[0,i]=True
                sessions[i]=s
                predictions[i]=p
            ready=time.perf_counter()
            chosen=choose(X,ok,[x["case"] for x in records],method,budget,library)
            slots=np.flatnonzero(chosen[0]).tolist()
            # Bind all decisions to the first-pass evidence before opening the review model.
            lock=dict(number=n,method=method,budget=budget,batch=batch,slots=slots,memory_pin=memory_pin,
                      eligible=np.flatnonzero(ok[0]).tolist(),first_pass=X[0].tolist(),members=raw,
                      input_hashes=[r["identity"] for r in records])
            order_file=dst.with_suffix(".order")
            with order_file.open("xb") as f: f.write(packed_json(lock))
            for i in slots:
                await self.add_review(records[i],sessions[i],predictions[i])
            tools=[c["tool"] for row in records for c in row["first"]+row.get("second",[])]
            check(tools.count("rs_snunet_c16_detect_buildings")==len(slots) and
                  tools.count("rs_tinycd_detect_buildings")==int(ok.sum()),"incorrect live call count")
            check(not any("alignment" in x or "registration" in x for x in tools),"unexpected service")
            summary=dict(number=n,policy=method,batch=batch,budget=budget,detectors=int(ok.sum()),
                         reviews=len(slots),selected=slots,primary_ms=round((ready-start)*1000,3),
                         total_ms=round((time.perf_counter()-start)*1000,3),order_sha256=_file_hash(order_file))
            save(dst,dict(**summary,config=self.cfg_pin,cases=records,transport=self.directory.name))
        return summary


def create_server(study):
    @asynccontextmanager
    async def lifespan(app):
        try: yield {}
        finally: await study.close()
    server=FastMCP("scene_c_study",lifespan=lifespan)
    @server.tool()
    async def measure_parent(split:str,number:int) -> dict:
        """Measure a pre-approved public LEVIR pair on both arms. No caller-specified paths, labels or API."""
        async with study.lock:
            return await study.parent(split,number)
    @server.tool()
    async def review_parent(number:int,policy:str,budget:int,batch:str,memory_pin:str="") -> dict:
        """Run a new quota-limited review of a public 1024 test pair. No test labels or cached predictions."""
        async with study.lock:
            return await study.live(number,policy,budget,batch,memory_pin)

    return server

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    args=p.parse_args()
    create_server(Study(args.config,args.sha256)).run(transport="stdio")

if __name__=="__main__":
    main()
