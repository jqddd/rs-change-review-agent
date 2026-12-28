"""Mac resource adapter for the deployed Prithvi stdio service.

Keep the registered function, schema, weights and output paths. Return unreachable
Python objects and unused malloc pages after each actual tool invocation.
"""
import gc,sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
MAC=HERE.parents[3]/'Change-Agent-Mac'
sys.path[:0]=[str(HERE),str(MAC)]
from mac_pressure import trim,usage

def verify():
    pins=json.loads((HERE/'release.json').read_bytes())['files']
    for fn in ('mcp_services/prithvi_burn/server.py','algorithms/prithvi_burn/inference.py',
               'algorithms/prithvi_burn/burn_scars_config.yaml','algorithms/prithvi_burn/checkpoint.json',
               'algorithms/multidomain_common.py'):
        p=MAC/fn
        if hashlib.sha256(p.read_bytes()).hexdigest()!=pins[str(p)]:raise RuntimeError('T09 source drift')
def serve():
    verify()
    from mcp_services.prithvi_burn.server import mcp
    async def call_then_release(name,arguments):
        try:
            return await mcp.call_tool(name,arguments)
        finally:
            before=usage()['footprint_mib']
            retired=gc.collect()
            released=trim()
            after=usage()['footprint_mib']
            print("RS_MEMORY",json.dumps(dict(before_mib=before,after_mib=after,
                  objects=retired,released_mib=released)),file=sys.stderr,flush=True)
    # FastMCP routes the identical call_tool implementation through this cleanup frame.
    mcp._mcp_server.call_tool(validate_input=False)(call_then_release)
    mcp.run(transport='stdio')
if __name__=='__main__':serve()
