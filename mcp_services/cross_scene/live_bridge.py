"""Persist the original local MCP sessions for repeated calls on one registered job."""
from .pipeline import *
from datetime import timedelta
from contextlib import AsyncExitStack
from agent_framework.adaptive import plan_goal
from agent_framework.mcp_bridge import server_parameters
from mcp.client.stdio import stdio_client
from mcp import ClientSession
from mcp.types import CallToolResult

class Pool:
    """Use one owner task per stdio connection. Preserve the bridge's verification."""
    def __init__(self,root,services,catalog,local_scene=None):
        self.root=root;self.services=services;self.catalog=catalog
        self.pool={};self.loop=asyncio.get_running_loop()
        self.scene=local_scene or {}
        self.elapsed=[]
    async def owner(self,server,queue,started):
        specs=self.services[server]
        life=timedelta(seconds=600)
        try:
            with (self.root/f"{server}.stderr.log").open("a") as log:
                params=server_parameters(server,specs,"cpu")
                async with stdio_client(params,errlog=log) as (read,write):
                    async with ClientSession(read,write,read_timeout_seconds=life) as session:
                        await session.initialize()
                        names=[tool.name for tool in (await session.list_tools()).tools]
                        check(len(names)==len(set(names)),"duplicate live tool names")
                        expected={k for k,v in self.catalog.items() if v["server"]==server}
                        check(expected and expected<=set(names),"live tool catalog drift")
                        started.set_result(True)
                        while True:
                            row=await queue.get()
                            if row is None:return
                            tool,arguments,result=row
                            try:
                                reply=await session.call_tool(tool,arguments=arguments,read_timeout_seconds=life)
                            except Exception as exc:
                                if not result.done():result.set_exception(exc)
                                raise
                            if not result.done():result.set_result(reply)
        except BaseException as exc:
            if not started.done():started.set_exception(exc)
            raise
    async def submit(self,server,tool,args):
        check(self.catalog[tool]["server"]==server,"unexpected server")
        if tool in self.scene:
            invoke,alias=self.scene[tool]
            return CallToolResult.model_validate(await invoke(alias,tool,args))
        if server not in self.pool:
            queue=asyncio.Queue()
            started=self.loop.create_future()
            job=self.loop.create_task(self.owner(server,queue,started))
            self.pool[server]=(queue,job)
            await asyncio.wait_for(started,200)
        queue,job=self.pool[server]
        if job.done():
            await job
            raise RuntimeError("MCP connection closed")
        result=self.loop.create_future()
        await queue.put((tool,args,result))
        return await asyncio.wait_for(result,625)
    async def stop(self):
        for queue,job in self.pool.values():
            if not job.done():await queue.put(None)
        results=await asyncio.gather(*(job for _,job in self.pool.values()),return_exceptions=True)
        self.pool={}
        for r in results:
            if isinstance(r,BaseException):raise r
    def bridge(self,folder):
        bridge=SharedBridge(self.services,folder,device="cpu",quiet=True)
        bridge.pool=self;bridge.tools=self.catalog
        return bridge

class SharedBridge(MCPBridge):
    async def _call(self,server,tool,arguments):
        request=asyncio.run_coroutine_threadsafe(self.pool.submit(server,tool,arguments),self.pool.loop)
        return await asyncio.wrap_future(request)

def field_names(fields):
    """Use the input field names and only the same manifest keys as agent_framework.adaptive."""
    keys={"before":"image_before","after":"image_after","manifest":"analysis_manifest","update":"update_manifest","state":"state_path"}
    data={"provided":sorted(keys[k] for k in fields)}
    for key in ("manifest","update"):
        if key in fields:
            obj=load(fields[key])
            data[keys[key]]=sorted(set(obj)&{"before","after","point","registration","series_path","event_date","observations","as_of","sensor","bands"})
    return data

class Repeated:
    """Reuse only identical goal prompts in a homogeneous batch. Never cache model/route decisions."""
    def __init__(self,language):
        self.backend=language
        self.intents={};self.reused=0;self.native=0
    def chat(self,messages):
        body=json.loads(messages[-1]["content"])
        is_goal=set(body)=={"question","inputs"}
        key=hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        if is_goal and key in self.intents:
            self.reused+=1
            return self.intents[key]
        answer=self.backend.chat(messages);self.native+=1
        if is_goal:self.intents[key]=answer
        return answer
    def record(self):
        return dict(native_calls=self.native,reused_goal_prompts=self.reused,goal_prompts=self.intents)

def root_for(name,batch,pin,loc):
    check(re.fullmatch(r"[a-z][a-z0-9_]{1,28}",name) and re.fullmatch(r"[0-9a-f]{16}",batch),"bad job id")
    cfg=load(pinned(D/"protocol"/(name+".job.json"),pin))
    for path,h in cfg["code"].items():pinned(Path(path),h)
    root=D/loc/batch
    root.mkdir(parents=True,exist_ok=False)
    receipt=dict(batch=batch,name=name,seal=pin)
    save(root/"session.json",receipt)
    return cfg,root,receipt

def close_run(receipt,root,rows,fields):
    save(root/"closed.json",dict(**receipt,receipts=rows,**fields))
    return {**receipt,"count":len(rows),"sha256":sha(root/"closed.json")}
