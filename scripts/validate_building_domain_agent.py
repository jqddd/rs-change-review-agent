"""Original Lagent -> MCP -> real domain checkpoints, without an API key.

Scripted LLM selections prove execution plumbing only, not intelligent routing.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from agent_framework.mcp_bridge import MCPBridge, load_services
from agent_framework.lagent_agent import run_agent
from scripts.validate_mcp_agent import ScriptedLLM


def main():
    out = ROOT/'reports/building-domain-integration-20261205/agent'
    services=load_services(ROOT/'configs/agent/services.json','tinycd,tinycd_whu,changer_s2looking')
    bridge=MCPBridge(services,out/'discovery',device='cpu')
    bridge.discover()
    assert len(bridge.tools)==3 and not bridge.discovery_errors, bridge.discovery_errors
    cases=[('whu','rs_tinycd_whu_detect_buildings',ROOT/'Multi_change/demo_images/A.png',ROOT/'Multi_change/demo_images/B.png','Real RGB demo, not an independent WHU accuracy test'),
           ('side_looking_contract','rs_changer_s2looking_detect_buildings',ROOT/'RS-Dataset/mcp-smoke/building-domains/A.png',ROOT/'RS-Dataset/mcp-smoke/building-domains/B.png','Synthetic1024 protocol input, not real S2Looking imagery')]
    results=[]
    for name,tool,a,b,scope in cases:
        case=MCPBridge(services,out/name,device='cpu');case.tools=bridge.tools
        calls=[(tool,{'image_before':str(a),'image_after':str(b)})]
        llm=ScriptedLLM(calls,case)
        result=run_agent('实际调用所选建筑变化工具并返回结果',llm,case,require_tool=True)
        assert result['status']=='completed' and result['successful_tool_calls']==1, result
        assert llm.seen_observations==1
        results.append({'case':name,'status':'passed','scope':scope,'record':str(out/name/'agent_result.json')})
    summary={'status':'passed','services':3,'tools':3,'scripted_selection_only':True,'LLM_autonomous_routing_verified':False,'cases':results}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
