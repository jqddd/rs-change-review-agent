import asyncio, os,sys, json,pathlib,hashlib, tempfile
from datetime import timedelta
from agent_framework.scene_intent import resolve_scene_intent
from mcp_services.cross_scene.bindings import bind_pair
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image
from pathlib import Path
cc=Path(os.environ["CC"])
batch = json.loads((cc/'deepseek/dsfresh.json').read_bytes())['batch']
if len(batch)!=16 or any(ch not in '0123456789abcdef' for ch in batch): raise ValueError('Invalid reference batch')
ref=cc/'panels'/batch/'live'
read=lambda p:json.loads(p.read_bytes())
mac=Path(os.environ["MAC"]); v=Path(os.environ["VFY"])
root=Path(tempfile.mkdtemp(prefix="live-",dir=v))
src=read(cc/'protocol/dsfresh.entries.json')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
questions={
 "T03s": "请给出两期影像的混合地物二值变化掩膜。",
 "T03l": "请计算两张图中混合地物的整体二值变化。",
 "T02": "帮我从两幅图里标出道路的变化范围。",
 "T04": "请检测两期影像的语义地类变化并返回转移关系。",
 "T05": "只看森林覆盖的变化区域，给我一张掩膜。",
 "T06": "请检测耕地变化，标出对应范围。"
}
answers={}
for k,entry in src.items():
 a=read(ref/k/"adaptive_result.json")
 if a["status"]!="completed":continue
 task=a['intent']['task']
 token=task if task!='T03' else task+('s' if len(a['prechecks'][0]['candidates'])==2 else 'l')
 if token not in answers: answers[token]=(k,entry,a)

async def run(token):
 k,entry,a=answers[token];target=a['intent']['task']
 q=questions[token];p=root/(token+".txt");p.write_text(q)
 paths=entry['inputs'];print(token,resolve_scene_intent(q).status,flush=True)
 output=bind_pair(p,paths['before'],paths['after'],work_root=root,config=mac/"work/mac-arm64/services.json",
    selector_python=mac/"work/mac-arm64/envs/domain_review/bin/python",checkpoint_root=mac,confirm_alignment=True)
 server=read(output)['mcpServers']['scene_router'];args=StdioServerParameters(**{k:server[k] for k in ('command','args','env','cwd')})
 async with stdio_client(args) as io:
    async with ClientSession(*io,read_timeout_seconds=timedelta(seconds=450)) as client:
        await client.initialize()
        tool=next(t for t in (await client.list_tools()).tools if t.name=="route")
        assert "产物选择" in tool.description and "task_id" in tool.inputSchema["properties"]
        # Submit the task as RSPi's model would. The MCP server must validate the original text.
        first=await client.call_tool("route",{"task_id":target});print("route",first.structuredContent["status"],flush=True)
        assert first.structuredContent['status']=='routed'
        resp=await client.call_tool("run_legacy",{});print("call",resp.structuredContent["status"],flush=True)
        retry=await client.call_tool("run_legacy",{});assert retry.isError
 folders=list(output.parent.glob("legacy-*"));assert len(folders)==1
 actual=read(folders[0]/"adaptive_result.json")
 print("trace",token,actual["status"],flush=True)
 assert actual["status"]==a["status"] and resp.structuredContent["status"]=="delivered"
 assert actual['decisions'][0]['tool']==a['decisions'][0]['tool']
 if token=='T03s':assert actual['guidance']['selection']=='prior_rank'
 for art in a['deliveries'][0]['artifacts']:
    if art in ('mask_label','transition_label','semantic_before','semantic_after'):
        x=actual['deliveries'][0]['artifacts'][art];y=a['deliveries'][0]['artifacts'][art]
        if digest(x)!=digest(y):
            with Image.open(x) as u, Image.open(y) as z: assert u.size==z.size and u.tobytes()==z.tobytes()
        print(token,art,'identical',flush=True)
 return token

async def main():
 ok=[]
 for name in sys.argv[1:] or list(questions):
    try:ok.append(await run(name))
    except Exception as e:
        import traceback;traceback.print_exc()
 print("completed",ok,flush=True)
 assert len(ok)==len(sys.argv[1:] or questions)
asyncio.run(main())
