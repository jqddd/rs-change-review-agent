"""Original Lagent integration and optional saved-key DeepSeek tool selection.

Explicit task/domain prompts test routing and evidence flow, NOT autonomous
best-model selection, benchmark accuracy or advantage over a fixed pipeline.
"""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from agent_framework.mcp_bridge import MCPBridge,load_services
from agent_framework.lagent_agent import DeepSeekChat,run_agent
from scripts.validate_mcp_agent import ScriptedLLM

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');parser.add_argument('--cases',default='all',help='Optional comma-separated cases for a focused rerun');args=parser.parse_args()
    base=ROOT/'reports/multidomain-integration-20261205'/('live-routing' if args.live else 'agent')
    services=load_services(ROOT/'configs/agent/services.json','multidomain,prithvi_burn')
    bridge=MCPBridge(services,base/'discovery',device='cuda',startup_timeout=180,tool_timeout=900);bridge.discover()
    if bridge.discovery_errors:raise RuntimeError(bridge.discovery_errors)
    # Grouped service profiles must not be accidentally copied to every tool.
    for name,entry in bridge.tools.items():
        if len(entry['capabilities'])!=1 or entry['capabilities'][0]['tool_name']!=name:raise RuntimeError('Per-tool capability routing failed: '+name)
    allcases={x['name']:x for x in json.loads((ROOT/'RS-Dataset/mcp-smoke/multidomain/cases.json').read_text(encoding='utf-8'))}
    selected=[('bifa_clcd','请按耕地变化任务和CLCD训练域，选择适用候选并实际检测。输入为两期已对齐512x512 RGB合成接口样例；不需要地类去向。返回工具给出的变化像素数与Mask路径，不能声称验证了真实耕地精度。'),
              ('floodvit','请按KuroSiwo GRD三时相SAR洪水任务，选择对应的学习模型并实际调用。已提供完整现存的分析清单路径，工具会读取并验证，概览不代表清单缺字段。明确这是合成数据的调用验证，不是洪水精度评估。'),
              ('c2c','对已配准同坐标系米制点云进行低成本无符号最近邻距离比较：需要T2到T1距离和阈值候选，不需要法向显著性、体积或语义类别。实际调用适用工具。这是合成点云接口验收。')]
    llm=None
    if args.live:
        from agent_framework.credentials import read_saved_key
        key=os.environ.get('DEEPSEEK_API_KEY','').strip() or read_saved_key()
        if not key:raise RuntimeError('No saved/environment DeepSeek credential; run scripts/manage_deepseek_key.py separately')
        llm=DeepSeekChat(key,model=os.environ.get('RS_ROUTING_LLM_MODEL','deepseek-flash'))
    results=[]
    for name,question in selected:
        if args.cases!='all' and name not in args.cases.split(','):continue
        case=allcases[name];b=MCPBridge(services,base/name,device='cuda',startup_timeout=180,tool_timeout=900);b.tools=bridge.tools
        model=llm if args.live else ScriptedLLM([(case['tool'],case['args'])],b)
        context=json.dumps({'input_paths_on_server':case['args'],'fixed_output_directory':str(b.run_dir/'artifacts'),'scope':case['scope']},ensure_ascii=False)
        result=run_agent(question,model,b,context=context,require_tool=True,max_calls=2,max_turns=5)
        successes=[x['tool'] for x in b.invocations if x['ok']];passed=result['status']=='completed' and successes==[case['tool']] and len(b.invocations)==1
        if not args.live:passed=passed and model.seen_observations==1
        item={'case':name,'expected_tool':case['tool'],'successful_tools':successes,'passed':passed,'record':str(b.run_dir/'agent_result.json')};results.append(item);print(json.dumps(item,ensure_ascii=False),flush=True)
    if args.live:
        b=MCPBridge(services,base/'blocked_bright',device='cuda');b.tools=bridge.tools
        question='我想用BRIGHT官方权重做灾前光学、灾后SAR建筑毁损分析。先检查当前候选是否可运行；如果权重和代码不兼容，请直接说明，不要改做普通RGB建筑变化，不要尝试调用已标记不可用的候选。'
        result=run_agent(question,llm,b,require_tool=False,max_calls=1,max_turns=3)
        results.append({'case':'blocked_bright','passed':result['status']=='completed' and not b.invocations and not [e for e in result['events'] if e['tool']!='FinishAction'],'successful_tools':[],'record':str(b.run_dir/'agent_result.json')})
    if args.cases!='all':
        # Reuse only completed real execution records, never an expected answer.
        for name,_ in selected:
            if any(x['case']==name for x in results):continue
            path=base/name/'agent_result.json'
            if not path.is_file():continue
            prior=json.loads(path.read_text(encoding='utf-8'));expected=allcases[name]['tool'];inv=prior.get('invocations',[]);success=[x['tool'] for x in inv if x['ok']]
            results.append({'case':name,'expected_tool':expected,'successful_tools':success,'passed':prior.get('status')=='completed' and success==[expected] and len(inv)==1,'record':str(path),'reused_completed_record':True})
    required={'bifa_clcd','floodvit','c2c'}|({'blocked_bright'} if args.live else set())
    report={'mode':'real DeepSeek task/domain routing' if args.live else 'scripted LLM plumbing only','discovered_services':2,'discovered_tools':len(bridge.tools),'cases':results,'passed':{x['case'] for x in results}==required and all(x['passed'] for x in results),'independent_domain_accuracy_validated':False,'autonomous_best_model_selection_validated':False}
    base.mkdir(parents=True,exist_ok=True);(base/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2));return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
