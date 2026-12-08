"""Opt-in real DeepSeek task/checkpoint routing; uses existing saved credentials.

No dataset accuracy claims. Prompt specifies a task domain, not tool names.
"""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from agent_framework.credentials import read_saved_key
from agent_framework.lagent_agent import DeepSeekChat, run_agent
from agent_framework.mcp_bridge import MCPBridge, load_services


def main():
    key=os.environ.get('DEEPSEEK_API_KEY','').strip() or read_saved_key()
    if not key:
        print('No saved credential; live routing not run. Run scripts/manage_deepseek_key.py to configure it.')
        return 2
    out=ROOT/'reports/building-domain-integration-20261205/live-routing'
    services=load_services(ROOT/'configs/agent/services.json','tinycd,tinycd_whu,changer_s2looking')
    bridge=MCPBridge(services,out/'discovery',device='cpu');bridge.discover()
    assert not bridge.discovery_errors,bridge.discovery_errors
    model=os.environ.get('RS_ROUTING_LLM_MODEL','deepseek-flash')
    llm=DeepSeekChat(key,model=model)
    scenarios=[
        ('whu','rs_tinycd_whu_detect_buildings',ROOT/'Multi_change/demo_images',
         '这是一轮接口验收：已提供两期已对齐256×256 RGB建筑演示图。请按WHU-CD训练域选择对应的建筑变化模型候选并实际调用，返回变化像素数和Mask路径。图像并非WHU独立测试集，不要声称验证过精度。'),
        ('s2looking','rs_changer_s2looking_detect_buildings',ROOT/'RS-Dataset/mcp-smoke/building-domains',
         '这是一轮接口验收：已提供两期1024×1024合成RGB图。请调用S2Looking训练域的建筑检测候选，返回真实工具结果和Mask路径。明确这是合成输入调用检查，不能声称真实侧视遥感精度。')]
    summary=[]
    for name,expected,images,question in scenarios:
        case=MCPBridge(services,out/name,device='cpu');case.tools=bridge.tools
        context=json.dumps({'input_paths_on_server':{'image_before':str(images/'A.png'),'image_after':str(images/'B.png')},
                            'fixed_output_directory':str(out/name/'artifacts')},ensure_ascii=False)
        result=run_agent(question,llm,case,context=context,require_tool=True,max_calls=2,max_turns=5)
        successful=[x['tool'] for x in case.invocations if x['ok']]
        passed=result['status']=='completed' and successful==[expected] and len(case.invocations)==1
        summary.append({'case':name,'expected_tool':expected,'successful_tools':successful,'passed':passed,
                        'record':str(out/name/'agent_result.json'),'scope':'Explicit-domain prompt routing; no autonomous best-model or scene accuracy proof'})
    report={'LLM_model':model,'cases':summary,'passed':all(x['passed'] for x in summary)}
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['passed'] else 1

if __name__=='__main__': raise SystemExit(main())
