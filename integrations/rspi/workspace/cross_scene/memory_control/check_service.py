"""Check registered MCP tool discovery, without starting a job."""
import sys,asyncio,secrets
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bounded import PLANS,HERE,D,S,sha,doc
from mcp import ClientSession
from mcp.client.stdio import stdio_client,StdioServerParameters
async def check(group):
    p,_,modes=PLANS[group]
    spec=doc(D/'release/endpoint.json')
    batch=secrets.token_hex(8)
    argv=['-I','-B','-u',str(HERE/'bounded.py'),'--group',group,'--mode',sorted(modes)[0],'--batch',batch,
          '--resources',sha(HERE/'release.json'),'--sha256',sha(D/p)]
    cfg=StdioServerParameters(command=spec['command'],args=argv,cwd=str(S),env=dict(spec['env'],HOME=str(D.parent/'workbench/home'),PATH='/usr/bin:/bin:/usr/sbin:/sbin'))
    async with stdio_client(cfg) as (r,w):
        async with ClientSession(r,w) as c:
            init=await c.initialize()
            assert init.serverInfo.name=='rs_cross_scene_workbench'
            tools=[a.name for a in (await c.list_tools()).tools]
            assert 'run_monitoring_panel' in tools
    print(group,batch,tools,flush=True)
for group in PLANS:asyncio.run(check(group))
