"""Offline adapter for the original live workbench. No access to an API or to the answer files."""
import sys,asyncio,time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
use_imports()
# Pool is imported by value inside the original tasks module. Install the registered guard first.
import bounded
if __name__=='__main__':bounded.install_allocator()
from mcp_services.cross_scene.tasks import Pool,Each,tools,validate,run_adaptive,save
from mcp.server.fastmcp import FastMCP
from adapter import Local
def one(pool,folder,entry,model):
    validate(entry)
    bridge=pool.bridge(folder)
    llm=Each(model)
    model.calls=[]
    trace=run_adaptive(bridge,llm,entry['question'],**entry['inputs'],confirm_alignment=True)
    need(llm.goals==1 and len(model.calls)==llm.goals+llm.choices,'missing prompt step')
    save(folder/'planner.json',model.calls)
    validate(entry)
    if not (folder/'invocations.json').is_file():save(folder/'invocations.json',[])
    return dict(status=trace['status'],reason=trace.get('reason'),intent=trace.get('intent'),
           decisions=trace.get('decisions',[]),precheck=[a['candidates'] for a in trace.get('prechecks',[])],
           calls=trace['stages'],deliveries=trace['deliveries'],
           artifacts={v['path']:v['sha256'] for call in bridge.invocations for v in call.get('verified_artifacts',[])},
           files={s:filehash(folder/s) for s in ('adaptive_result.json','invocations.json','planner.json')})
async def apply(job,batch,seal):
    spec,limits=checked(job,batch,seal)
    cfg,catalog=order(job)
    sequence=cfg['order']
    need(spec['count']==len(sequence) and spec['order']==digest('\n'.join(sequence)),'different sequence')
    first=read(ensure(R/(job+'.first.json'),spec['first']))
    history=read(ensure(D/'confirmation/history.json',cfg['history']))
    need(history['n']==12 and len(first)==spec['unique'],'wrong history')
    # Do not pass example IDs or per-image grades to the adapter.
    model=Local(first,history['f1'])
    services,registered=tools()
    root=RUN/batch
    root.mkdir(parents=True,exist_ok=False)
    (root/'decisions').mkdir()
    step=cfg['reset_after']
    receipts={};actions=Counter();states=Counter()
    start=time.monotonic()
    print('RSPi reuse',job,batch,len(sequence),file=sys.stderr,flush=True)
    for i in range(0,len(sequence),step):
        work=root/'services'/str(i)
        work.mkdir(parents=True)
        pool=Pool(work,services,registered)
        need(hasattr(pool,'resource_gate'),'missing resource guard')
        try:
            for k in sequence[i:i+step]:
                row=await asyncio.to_thread(one,pool,root/'live'/k,catalog[k],model)
                for item in model.calls:actions[item['method']]+=1
                states[row['status']]+=1
                target=root/'decisions'/(k+'.json')
                save(target,row)
                receipts[k]=filehash(target)
                if len(receipts)==1 or len(receipts)%20==0 or len(receipts)==len(sequence):
                    print('RSPi reuse progress',job,len(receipts),len(sequence),dict(actions),file=sys.stderr,flush=True)
        finally:await pool.stop()
    need(model.shared.native==actions['first']==len(first)and model.shared.reused==actions['repeat']
        and actions['repeat']+actions['first']==len(sequence),'unexpected call count')
    need(list(receipts)==sequence,'incomplete order')
    record=dict(job=job,batch=batch,seal=seal,order=sequence,receipts=receipts,actions=dict(actions),
                states=dict(states),seconds=time.monotonic()-start,mode='offline-first-answer')
    write(root/'closed.json',record)
    return dict(job=job,batch=batch,registered=seal,count=len(sequence),sha256=filehash(root/'closed.json'))
def build(mode,short,seal):
    app=FastMCP('rs_cross_scene_reuse')
    @app.tool()
    async def run_reuse_panel(job:str,batch:str)->dict:
        """Test exactly one registered series locally. No user paths or external LLM access."""
        need(mode==job and short==batch,'wrong registered operation')
        return await apply(job,batch,seal)
    return app
if __name__=='__main__':
    job,batch,seal=sys.argv[1:]
    need(Path.cwd()==S and not any(os.environ.get(k)for k in ('DEEPSEEK_API_KEY','OPENAI_API_KEY')),'unexpected workbench')
    checked(job,batch,seal)
    build(job,batch,seal).run(transport='stdio')
