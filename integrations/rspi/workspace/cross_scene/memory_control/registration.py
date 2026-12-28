"""Record a supplementary resource profile separately from the original study seals."""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
D=HERE.parent
S=D.parent/'source'
MAC=D.parents[2]/'Change-Agent-Mac'
files=[MAC/p for p in ('mcp_services/prithvi_burn/server.py','algorithms/prithvi_burn/inference.py','algorithms/prithvi_burn/checkpoint.json','algorithms/prithvi_burn/burn_scars_config.yaml','algorithms/multidomain_common.py','mcp_services/multidomain/server.py','algorithms/bifa/inference.py')]
# New installations have no preceding local profiles. Never ignore partial archives.
fresh='--new-workspace' in sys.argv[1:]
history=[HERE/'evidence'/('rev'+str(i))/'release.json' for i in (1,2,3)]
if fresh:
    if any(p.exists() for p in history):raise ValueError('existing profile history')
else:
    files.extend(history)
files+=[D/p for p in ('discovery/audit.json','discovery/services.json','release/endpoint.json','release/workbench.json','confirmation/release.json','paired/release.json','deepseek/release.json','deepseek/readback.json')]
files+=[S/p for p in ('mcp_services/cross_scene/live_bridge.py','agent_framework/mcp_bridge.py')]
files+=[HERE/p for p in ('mac_pressure.py','admission.py','bounded.py','registration.py','burn_entry.py')]
limited='--precheck' in sys.argv[1:]
if not limited:
    files += [HERE/p for p in ('driver.mjs','web.mjs','host.mjs','RESOURCE.md','test_memory.py','test_mcp.py')]
    files += [D.parent/'workbench/agent/extensions/rs-bounded.ts']
path=HERE/'release.json'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
info=dict(files={str(p):h(p) for p in files},preflight=limited,
  limits=dict(start_swap_mib=2800,swap_abs_mib=4096,swap_delta_mib=2048,
              group_mib=9600,warning_timeout=90,process_mib=6400,seconds=12*3600,period_s=.25))
if path.exists():
    old=json.loads(path.read_bytes())
    if not old['preflight']:
        old.pop('utc')
        if info!=old:raise RuntimeError('resource profile already sealed')
        print(h(path));sys.exit()
info['utc']=datetime.now(timezone.utc).isoformat(timespec="seconds")
path.write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
print(h(path))
