"""Plan multiple independent deliveries. User-supplied aliases own all file paths."""
import json
from pathlib import Path
import re
from types import SimpleNamespace

from requests import RequestException
from agent_framework.adaptive import TASKS, Stop, ask, run_adaptive, steps

FIELDS={'before','after','manifest','update','state'}
RGB={'T01','T02','T03','T04','T05'}
PROMPT="""将遥感请求拆成独立交付目标，只输出 JSON 对象 {"goals":[{"source":"A","task":"T01","operation":"detect","requirement":"standard"}]}。
source 只能用用户指定的数据组代号。只有一组时可省略用户对组的指代。缺少或歧义无法绑定时返回空数组。
按用户要求顺序列出所有独立任务。同一组要求分别出图时每个任务独立列出，重复要求合并。跳过被明确排除的目标或只作背景的事物。
多类地物合为一张二值图用 T03，要求分别给两期地类和地类转换用 T04。不要给未要求的分析。
operation 默认 detect，T07 为 initialize、update 或 chain（先建状态再更新，只列一次），T18 为 automatic 或 point。
requirement 默认 standard。明确要求显著性三维距离、燃烧指数差、耕地概率转换、光谱向量变化、带水体坡度约束的新增淹没时，
分别用 significance、dnbr、crop_transition、cva、new_flood。逐栋体积、树种等超出能力的交付用最接近的任务及 unsupported。
可选 priority 为 balanced、precision、recall、speed。不输出路径、工具名、代码或其他字段。任务表 """+json.dumps(TASKS,ensure_ascii=False)


def load_sources(path):
    path=Path(path).resolve()
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data,dict) or not data or len(data)>18:
        raise ValueError('Expected 1 to 18 named inputs')
    sources={}
    for key,values in data.items():
        if not re.fullmatch('[A-Z][0-9]?',key) or not isinstance(values,dict):
            raise ValueError('Expected input aliases such as A, B or C1')
        paths=set(values)-{'confirm_alignment'}
        if not paths or not paths<=FIELDS or type(values.get('confirm_alignment',False))!=bool:
            raise ValueError('Invalid source fields')
        if any(not isinstance(values[k],str) or not values[k].strip() for k in paths):
            raise ValueError('Expected file paths')
        sources[key]={k:str((path.parent/values[k]).resolve()) for k in sorted(paths)}
        if values.get('confirm_alignment'):
            sources[key]['confirm_alignment']=True
    return sources


def plan_multi(llm,question,sources):
    metadata={k:sorted(FIELDS.intersection(v)) for k,v in sources.items()}
    return ask(llm,PROMPT,dict(question=question,inputs=metadata))


def validate(plan,sources,budget):
    goals=plan.get('goals') if isinstance(plan,dict) else None
    if not isinstance(goals,list) or not goals:
        raise Stop('needs_input','clarify_goals_or_source')
    if len(goals)>18:
        raise Stop('unsupported','too_many_goals')
    prepared=[]
    seen=set()
    for g in goals:
        if not isinstance(g,dict) or set(g)-{'source','task','operation','requirement','priority'}:
            raise Stop('needs_review','invalid_goal_fields')
        alias=g.get('source')
        if not isinstance(alias,str) or alias not in sources:
            raise Stop('needs_input','unknown_source')
        target={k:v for k,v in g.items() if k!='source'}
        ops=steps(target)
        key=(alias,target['task'])
        if key in seen:
            raise Stop('needs_review','duplicate_or_conflicting_goal')
        seen.add(key)
        data=sources[alias]
        fields=set(data)-{'confirm_alignment'}
        signatures=[{'before','after'}] if target['task'] in RGB else [{'manifest'}]
        if ops==['initialize','update']:
            signatures=[{'manifest','update'}]
        elif ops==['update']:
            signatures=[{'manifest','state'},{'update','state'}]
        if fields not in signatures or not all(Path(data[k]).is_file() for k in fields):
            raise Stop('needs_input','missing_or_incompatible_input:'+alias)
        prepared.append((alias,target,2*len(ops)))
    if sum(r[2] for r in prepared)>budget:
        raise Stop('budget_exhausted','insufficient_budget_for_all_goals')
    return prepared


def run_multi(bridge,llm,question,sources,*,max_calls=12):
    trace=dict(question=question,children=[],calls=0,max_calls=max_calls,status='failed')
    try:
        plan=plan_multi(llm,question,sources)
        trace['plan']=plan
        prepared=validate(plan,sources,max_calls)
        reserve=sum(row[2] for row in prepared)
        for i,(alias,goal,minimum) in enumerate(prepared,1):
            reserve-=minimum
            available=max_calls-trace['calls']-reserve
            folder=bridge.run_dir/f"{i:02d}-{alias}-{goal['task']}"
            folder.mkdir(parents=True,exist_ok=False)
            child=SimpleNamespace(run_dir=folder,tools=bridge.tools,invoke=bridge.invoke)
            result=run_adaptive(child,llm,question,intent=goal,max_calls=available,**sources[alias])
            trace['calls']+=result['calls']
            trace['children'].append(dict(source=alias,task=goal['task'],status=result['status'],
                calls=result['calls'],reason=result['reason'],deliveries=result['deliveries'],
                record=str(folder/'adaptive_result.json')))
        statuses={c['status'] for c in trace['children']}
        if statuses=={'completed'}:
            trace.update(status='completed',reason='all_requested_goals_completed')
        elif 'completed' in statuses:
            trace.update(status='partial',reason='one_or_more_goals_incomplete')
        else:
            trace.update(status=next(iter(statuses)) if len(statuses)==1 else 'needs_review',
                         reason='no_completed_goals')
    except Stop as exc:
        trace.update(status=exc.status,reason=str(exc))
    except (ValueError,KeyError,TypeError,RuntimeError,OSError,RequestException) as exc:
        trace.update(status='failed',reason=type(exc).__name__)
    (bridge.run_dir/'multi_result.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2),encoding='utf8')
    return trace
