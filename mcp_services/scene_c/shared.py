"""Stream a fixed public test collection, then spend one global review budget.

Each consecutive step processes one registered parent in the same study transport.
Only windows still competing for the quota retain private first-pass working files.
The final selected set is sealed before any expert call. No labels or cached test
predictions are accessed by this server.
"""
from __future__ import annotations
import argparse,os,json,tempfile,time,heapq,re
from pathlib import Path
from contextlib import asynccontextmanager
import numpy as np
from mcp.server.fastmcp import FastMCP
from .study import Study,check,filepin,save,packed_json,_file_hash
from .review_policy import score,choose,features,priority,METHODS
from .coverage_policy import covered

class Shared:
    def __init__(self,study,policy,batch,memory_pin):
        self.study=study
        self.limit=study.cfg["archives"]["test"]["count"]
        self.policy=policy
        self.batch=batch
        self.pin=memory_pin
        self.quota=8 if policy=="half" else 2
        self.capacity=self.limit if policy=="balanced" else self.limit*self.quota
        self.reserved={}
        self.metric="uncertain" if policy in ("balanced","half") else policy
        check(policy in ("uncertain","knn","area","balanced","half"),"unexpected pool strategy")
        check(re.fullmatch("[a-f0-9]{16}",batch),"invalid pool batch")
        self.library=None
        if policy=="knn":
            lib=filepin(study.root/"library.json",memory_pin)
            self.library=json.loads(lib.read_text())["sizes"]["64"]
        else:check(memory_pin=="","unexpected training data")
        self.output=study.root/"shared"/batch
        self.output.mkdir(parents=True,mode=0o700,exist_ok=False)
        self.heap=[]
        self.pending={}
        self.keys=[]
        self.records=[]
        self.ready=False
        self.x=np.zeros((self.limit,16,len(METHODS)))
        self.ok=np.zeros((self.limit,16),bool)
        self.last=0
        self.started=time.perf_counter()

    def clear(self):
        for folder,_,_ in self.pending.values():folder.cleanup()
        self.pending.clear()
        self.heap.clear()
        self.reserved.clear()

    def consider(self,rank,slot,folder,session,p):
        # Exactly the same total order as review_policy.select, including ties.
        entry=(float(rank),-priority(self.keys[slot]),-slot)
        if self.policy=="balanced":
            scene=slot//16
            best=self.reserved.get(scene)
            if best is None or entry>best:
                self.reserved[scene]=entry
                self.pending[slot]=(folder,session,p)
                if best is None:return
                # The displaced top window can still compete for an extra review.
                entry=best
                slot=-entry[2]
                folder,session,p=self.pending.pop(slot)
        if len(self.heap)==self.capacity and entry<=self.heap[0]:
            folder.cleanup()
            return
        if len(self.heap)==self.capacity:
            removed=-heapq.heappop(self.heap)[2]
            self.pending.pop(removed)[0].cleanup()
        heapq.heappush(self.heap,entry)
        self.pending[slot]=(folder,session,p)

    async def next(self,n):
        check(not self.ready and n==self.last+1 and 1<=n<=self.limit,"non-sequential scene request")
        s=self.study
        await s.ensure()
        images,raw=s.source_pair("test",n)
        prefix=f"shared_{n}_"
        for i in range(16):
            folder=tempfile.TemporaryDirectory(dir=s.directory/"job",prefix=prefix)
            try:
                row,session,p,mask=await s.first("test",n,i,images,raw,Path(folder.name))
                self.keys.append(row["case"])
                self.records.append(row)
                if session is None:
                    folder.cleanup()
                    continue
                self.x[n-1,i]=features(p)
                self.ok[n-1,i]=True
                v=score(self.x[n-1:n,i:i+1,:],self.metric,self.library)[0,0]
                self.consider(v,(n-1)*16+i,folder,session,p)
            except BaseException:
                folder.cleanup()
                raise
        self.last=n
        if n!=self.limit:
            return dict(state="first_pass",number=n,detectors=int(self.ok.sum()),reviews=0,
                        retained=len(self.pending),batch=self.batch,policy=self.policy)
        return await self.finish()

    async def finish(self):
        chosen=(covered(self.x,self.ok,self.keys) if self.policy=="balanced"
                else choose(self.x,self.ok,self.keys,self.metric,self.quota,self.library,pooled=True))
        selected=np.flatnonzero(chosen.ravel()).tolist()
        check(all(slot in self.pending for slot in selected),"online cutoff lost an eligible candidate")
        order=dict(batch=self.batch,policy=self.policy,archive=self.study.cfg["archives"]["test"]["sha256"],
                   capacity=self.quota*self.limit,memory_pin=self.pin,selection=selected,keys=self.keys,ok=self.ok.tolist(),
                   first_pass=self.x.tolist(),inputs=[r["identity"] for r in self.records])
        orderfile=self.output/"first-pass.order"
        with orderfile.open("xb") as f:
            f.write(packed_json(order))
            f.flush()
            os.fsync(f.fileno())
        self.ready=True
        mid=time.perf_counter()
        for slot in selected:
            folder,session,p=self.pending[slot]
            await self.study.add_review(self.records[slot],session,p)
            folder.cleanup()
            del self.pending[slot]
        calls=[c["tool"] for row in self.records for c in row["first"]+row.get("second",[])]
        check(calls.count("rs_snunet_c16_detect_buildings")==len(selected)
              and calls.count("rs_tinycd_detect_buildings")==int(self.ok.sum()),"incorrect pooled budget")
        check(not any("alignment" in c or "registration" in c for c in calls),"unexpected transport")
        end=time.perf_counter()
        result=dict(state="reviewed",batch=self.batch,policy=self.policy,number=self.limit,
            reviews=len(selected),detectors=int(self.ok.sum()),total_calls=len(calls),
            reviewed_parents=int(chosen.any(axis=1).sum()),primary_s=round(mid-self.started,3),
            seconds=round(end-self.started,3),order_sha256=_file_hash(orderfile))
        save(self.output/"execution.json",dict(**result,transport=self.study.directory.name,
                    cases=self.records,config=self.study.cfg_pin))
        return result

def create_server(study):
    current=None
    @asynccontextmanager
    async def lifespan(app):
        try:yield {}
        finally:
            if current is not None: current.clear()
            await study.close()
    server=FastMCP("scene_c_batch",lifespan=lifespan)
    @server.tool()
    async def review_shared(number:int,policy:str,batch:str,memory_pin:str="")->dict:
        """Process the next public LEVIR test scene, 1 through 128 in one connection. Only step 128 runs secondary review."""
        nonlocal current
        async with study.lock:
            if current is None:
                check(number==1,"a batch must start at 1")
                current=Shared(study,policy,batch,memory_pin)
            check((policy,batch,memory_pin)==(current.policy,current.batch,current.pin),"batch identity changed")
            try:
                response=await current.next(number)
                if current.ready:
                    current.clear()
                    current=None
                return response
            except BaseException:
                current.clear()
                current=None
                raise
    return server

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    args=p.parse_args()
    create_server(Study(args.config,args.sha256)).run(transport="stdio")
if __name__=="__main__":main()
