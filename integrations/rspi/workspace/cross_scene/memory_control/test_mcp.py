"""Exercise the real offline T09 stdio MCP, with the same lifetime controls used by the batch."""
from pathlib import Path
import os, tempfile, sys, time, json, asyncio, hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bounded import D,MAC,S,doc,sha,supervise,install_allocator,require
async def exercise(n):
    install_allocator()
    from mcp_services.cross_scene import live_bridge as live
    from agent_framework.mcp_bridge import server_parameters
    from mcp.client.stdio import stdio_client
    from mcp import ClientSession
    services=doc(D/'discovery/services.json')
    for name,spec in services.items():
        old=server_parameters(name,spec,'cpu')
        new=live.server_parameters(name,spec,'cpu')
        if name=='prithvi_burn':
            assert new.model_copy(update={'args':old.args})==old and new.args[-1]==str(HERE/'burn_entry.py')
        else:assert new==old
    cfg=doc(D/'protocol/joinedbase.job.json')
    cat=doc(D/'protocol/joinedbase.entries.json')
    c=D/'panels/d9f92ad6cc2237d5'
    name='prithvi_burn'
    params=live.server_parameters(name,services[name],'cpu')
    with tempfile.TemporaryDirectory(dir=HERE) as path:
        async with stdio_client(params) as (read,write):
            async with ClientSession(read,write) as session:
                init=await session.initialize()
                tools=(await session.list_tools()).tools
                assert init.serverInfo.name=='rs_prithvi_burn' and [t.name for t in tools]==['rs_prithvi_segment_burn_scars']
                tool=tools[0].name
                index=0
                for k in cfg['order']:
                    entry=cat[k]
                    if 'manifest' not in entry['inputs']:continue
                    src=Path(entry['inputs']['manifest'])
                    if doc(src).get('task')!='prithvi_burn_scars':continue
                    assert src.is_relative_to(D/'pool') and all(sha(Path(p))==h for p,h in entry['pins'].items())
                    old=doc(c/'decisions'/(k+'.json'))
                    reply=await session.call_tool(tool,arguments={'analysis_manifest':str(src),'output_dir':path})
                    if reply.isError:raise ValueError(str(reply.content)[:260])
                    data=reply.structuredContent or json.loads(reply.content[0].text)
                    expected=old['deliveries'][0]
                    assert expected['summary']==data['summary']
                    files={a['kind']:Path(a['path']) for a in data['artifacts']}
                    for kind in ('valid_mask','mask_label'):
                        original=Path(expected['artifacts'][kind])
                        assert original.is_relative_to(c) and original.is_file()
                        assert sha(files[kind])==sha(original)==old['artifacts'][str(original)]
                    index+=1
                    print('verified MCP',index,k,flush=True)
                    if index==n:break
                assert index==n
def main():
    if len(sys.argv)==3 and sys.argv[1]=='--child':
        asyncio.run(exercise(int(sys.argv[2])));return
    n=int(sys.argv[1]) if len(sys.argv)>1 else 6
    require(0<n<=16,'n')
    log=HERE/'evidence'/('mcp-'+str(time.time_ns())+'.jsonl')
    cmd=[sys.executable,'-I','-B','-u',str(Path(__file__).resolve()),'--child',str(n)]
    limits=dict(doc(HERE/'release.json')['limits'],group_mib=5300,period_s=.1,seconds=540,swap_delta_mib=640)
    print('guard log',log.name,flush=True)
    sys.exit(supervise(cmd,log,limits,"mcp-test",quiet=True))
if __name__=='__main__':main()
