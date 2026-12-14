"""Actual stdio MCP discovery/inference with explicit fixture/accuracy boundaries."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from agent_framework.mcp_bridge import MCPBridge,load_services

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cases',default='all');parser.add_argument('--device',default='cuda',choices=['cpu','cuda','auto']);args=parser.parse_args()
    directory=ROOT/'reports/multidomain-integration-20261205/mcp';directory.mkdir(parents=True,exist_ok=True)
    services=load_services(ROOT/'configs/agent/services.json','multidomain,prithvi_burn');bridge=MCPBridge(services,directory/'discovery',startup_timeout=180,tool_timeout=900,device=args.device)
    bridge.discover()
    if bridge.discovery_errors:raise RuntimeError(bridge.discovery_errors)
    if len(bridge.tools)!=10:raise RuntimeError(f'Expected10 additional tools; got{len(bridge.tools)}')
    source=ROOT/'RS-Dataset/mcp-smoke/multidomain/cases.json';cases=json.loads(source.read_text(encoding='utf-8'));selected=set(args.cases.split(','));records=[]
    for case in cases:
        if args.cases!='all' and case['name'] not in selected:continue
        d=directory/case['name'];b=MCPBridge(services,d,device=case.get('device',args.device),startup_timeout=180,tool_timeout=900);b.tools=bridge.tools
        arguments={**case['args'],'output_dir':str(d/'artifacts')};record=b.invoke(case['tool'],arguments)
        passed=(not record['ok'] and case['expected_error'].lower() in record.get('error','').lower()) if 'expected_error' in case else record['ok']
        item={'case':case['name'],'tool':case['tool'],'inference_succeeded':record['ok'],'contract_passed':passed,'expected_error':case.get('expected_error'),'scope':case['scope'],'record':str(d/'invocations.json')}
        if record['ok']:item['diagnostics']=record['result']['diagnostics']
        else:item['error']=record.get('error','')
        records.append(item);print(json.dumps({k:v for k,v in item.items() if k!='diagnostics'},ensure_ascii=False),flush=True)
        (directory/'summary-latest.json').write_text(json.dumps({'cases':records,'all_contract_checks_passed':all(x['contract_passed'] for x in records),'independent_domain_accuracy_validated':False},ensure_ascii=False,indent=2),encoding='utf-8')
    (directory/('summary-'+args.cases.replace(',','_')+'.json')).write_text(json.dumps({'cases':records,'all_contract_checks_passed':all(x['contract_passed'] for x in records),'independent_domain_accuracy_validated':False},ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if records and all(x['contract_passed'] for x in records) else 1
if __name__=='__main__':raise SystemExit(main())
