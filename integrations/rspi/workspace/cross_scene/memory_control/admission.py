"""Bound idle detector processes, without inspecting input values, outputs or labels."""
import asyncio,json,os,time
from mac_pressure import tree,children,MemorySafety,memory

# MiB reserved for each active CPU service, including its idle allocation.
PEAK={'domain_review':360,'multidomain':6120,'prithvi_burn':3970,'forest_change':3420,
      'mci_road':2440,'fc_siam_diff':980,'bbunet':1720,'mambascd_second':3310,
      'changeformer_dsifn':2400}
TARGET=6950
def capacity(server,tool):
    if server=='multidomain' and tool not in ('rs_bifa_dsifn_detect_changes','rs_bifa_clcd_detect_changes'):
        return 2650
    return PEAK.get(server,2400)

def candidate(group,pids,active,forecast):
    # Never close the connection being used. All decisions are made before forwarding.
    active_use=group.get(pids.get(active),0)
    projected=sum(group.values())+max(0,forecast-active_use)
    if projected<=TARGET:return None
    eligible=[(group.get(pid,0),srv) for srv,pid in pids.items() if srv!=active and srv!='domain_review' and pid in group]
    if not eligible:return None  # The independent sampler still enforces the hard ceiling.
    return max(eligible)[1]
def change_service(server,previous,tool,calls):
    if server!="multidomain":return False
    return bool(previous and (previous!=tool or calls>=6))
def bounded_pool(base):
    class ResourcePool(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.resource_gate=asyncio.Lock()
            self.resource_pids={}
            self.resource_last={}
            self.resource_count={}
        async def release(self,evict,forecast,reason):
            group=tree(os.getpid())
            q,job=self.pool.pop(evict)
            pid=self.resource_pids.pop(evict)
            self.resource_last.pop(evict,None)
            self.resource_count.pop(evict,None)
            if not job.done():await q.put(None)
            await job
            saved=dict(utc=time.time(),service=evict,footprint_mib=group.get(pid),forecast_mib=forecast,reason=reason)
            with (self.root/'idle-releases.jsonl').open('a') as file:
                print(json.dumps(saved),file=file)
        async def cool(self):
            # Called only between RPCs. Never mix decisions across requests.
            if memory()['pressure']==1:return
            for name in list(self.resource_pids):
                if name!='domain_review':await self.release(name,0,"pressure")
            while memory()['pressure']!=1:await asyncio.sleep(.5)
        async def submit(self,server,tool,args):
            async with self.resource_gate:
                await self.cool()
                forecast=capacity(server,tool)
                if change_service(server,self.resource_last.get(server),tool,self.resource_count.get(server,0)):
                    await self.release(server,forecast,"separate-detectors")
                while True:
                    group=tree(os.getpid())
                    evict=candidate(group,self.resource_pids,server,forecast)
                    if evict is None:break
                    await self.release(evict,forecast,"reserve")
                await self.cool()
                new=server not in self.pool
                before=set(children(os.getpid())) if new else None
                reply=await super().submit(server,tool,args)
                if new and server in self.pool:
                    added=set(children(os.getpid()))-before
                    if len(added)!=1:raise MemorySafety('Cannot identify isolated tool process')
                    self.resource_pids[server]=added.pop()
                self.resource_last[server]=tool
                self.resource_count[server]=self.resource_count.get(server,0)+1
                await self.cool()
                return reply
    return ResourcePool
