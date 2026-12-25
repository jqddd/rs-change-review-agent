"""Shared intent, contract filtering, bounded execution and artifact verification."""
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError
from agent_framework import scene_guidance
from agent_framework.vision_scene import TASKS

SELECT = 'rs_select_change_tools'
POINT = 'rs_anychange_query_point'
UPDATE = 'rs_sccd_update_monitor'
INIT = 'rs_sccd_initialize_monitor'
AUTO = 'rs_anychange_detect_candidates'
M3C2 = 'rs_m3c2_detect_geometric_changes'
OUTPUTS = {
    'T04': {'semantic_before','semantic_after','transition_label','mask_label'},
    'T07': {'monitor_state','monitor_arrays'},
    'T11': {'damage_class','building_mask'},
    'T16': {'breakpoints','segments'},
    'T17': {'point_changes'},
    'T18': {'mask_label','candidate_metadata','candidate_masks'},
}
SPECIAL = {'rs_dynamicworld_detect_crop_conversions': {'candidate_mask','valid_mask'},
           'rs_sentinel1_detect_new_flood': {'new_flood_candidate','valid_mask'}}
REQUIRE = {
    'significance': ('T17', M3C2, 'native_parameters'),
    'dnbr': ('T09','rs_dnbr_detect_burn_changes','dnbr'),
    'crop_transition': ('T06','rs_dynamicworld_detect_crop_conversions','candidate_mask'),
    'cva': ('T15','rs_cva_detect_hyperspectral_changes','cva_magnitude'),
    'new_flood': ('T08','rs_sentinel1_detect_new_flood','new_flood_candidate'),
}
OPERATIONS = {'initialize': INIT,'update': UPDATE,'automatic': AUTO,'point': POINT}


class Stop(Exception):
    def __init__(self,status,reason):
        self.status=status
        super().__init__(reason)


def ask(llm,system,data):
    if llm is None:
        raise Stop('needs_review','planner_required')
    raw=llm.chat([{'role':'system','content':system},
                  {'role':'user','content':json.dumps(data,ensure_ascii=False)}])
    value=json.loads(raw.strip().removeprefix('```json').removesuffix('```').strip())
    if not isinstance(value,dict):
        raise Stop('needs_review','invalid_planner_response')
    return value


def plan_goal(llm,question,metadata,*,guided=False):
    """Never supply input file paths, reference answers or raw image bytes."""
    prompt = """把遥感需求规范为单个任务。只输出 JSON，字段 task、operation、requirement、priority、reason。
priority 仅选 balanced（默认）、recall（少漏检）、precision（少误报）、speed（优先速度）。
task 按任务表选择，目标不明用 unknown。operation 默认为 detect。
T07 初始化 initialize、已有状态更新 update、先初始化后更新 chain。T18 自动提取 automatic、指定位置查询 point。
requirement 默认为 standard。仅当明确要求时用 significance（三维显著性）、dnbr（双期燃烧指数差）、
crop_transition（耕地概率产品转换）、cva（高光谱向量）、new_flood（同轨SAR与水体坡度辅助约束）。
明确要求树种识别、按栋体积、从二值图判断新增方向或其他无支持输出，或多项独立任务，使用 unsupported。
不要因缺数据而改变任务。按意图选择，忽略被否定的要求。reason 为简短中文依据。不选算法、不生成代码。
任务表 """+json.dumps(TASKS,ensure_ascii=False)
    if guided:
        prompt += scene_guidance.GUIDE
    return ask(llm,prompt,dict(question=question,inputs=metadata))


def steps(plan):
    if not isinstance(plan,dict) or not all(isinstance(plan.get(k),str) for k in ('task','operation','requirement')):
        raise Stop('needs_review','malformed_plan')
    if plan.get('priority','balanced') not in ('balanced','recall','precision','speed'):
        raise Stop('needs_review','invalid_priority')
    task=plan.get('task')
    op=plan.get('operation')
    req=plan.get('requirement')
    if task=='unknown':
        raise Stop('needs_input','clarify_goal')
    if task not in TASKS:
        raise Stop('needs_review','invalid_task')
    if req=='unsupported':
        raise Stop('unsupported','requested_output_unavailable')
    if req!='standard' and (req not in REQUIRE or REQUIRE[req][0]!=task):
        raise Stop('needs_review','invalid_output_requirement')
    allowed={'T07':('initialize','update','chain'),'T18':('point','automatic')}.get(task,('detect',))
    if op not in allowed:
        raise Stop('needs_review','invalid_operation')
    return ['initialize','update'] if op=='chain' else [op]


def permitted(plan,op,tool):
    req=plan['requirement']
    return (op not in OPERATIONS or OPERATIONS[op]==tool) and (
        req=='standard' or REQUIRE[req][1]==tool)


def shortlist(plan,op,selection,tools,confirmed):
    if selection.get('task_id')!=plan['task'] or selection.get('operation')!=op:
        raise Stop('failed','selector_task_or_operation_mismatch')
    result={}
    for c in selection['candidates']:
        tool=c['tool']
        if c['status']!='precheck_passed' or tool not in tools or not permitted(plan,op,tool):
            continue
        if 'Independent alignment evidence' in c.get('remaining_checks',[]) and not confirmed:
            continue
        if any(p.get('available_for_inference') is False or
               str(p.get('operational_status','')).startswith('blocked_')
               for p in tools[tool].get('capabilities',[])):
            continue
        result[tool]=dict(algorithm=c.get('algorithm'),description=tools[tool].get('description','')[:450],
                          labels=c.get('output_labels'),reference=[
                              {k:r.get(k) for k in ('sample_count','metrics','cost')}
                              for r in c.get('reference_evidence',[])[:3]])
    return result


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(record,plan,tool,previous_state=None):
    result=record['result']
    evidence={f['path']:f['sha256'] for f in record['verified_artifacts']}
    kinds={}
    for a in result['artifacts']:
        path=str(Path(a['path']).resolve())
        if path not in evidence or not Path(path).is_file() or sha(path)!=evidence[path]:
            raise Stop('failed','artifact_verification_failed')
        kinds[a['kind']]=path
    required=SPECIAL.get(tool,OUTPUTS.get(plan['task'],{'mask_label'})) | {'run_record'}
    if plan['requirement'] in REQUIRE:
        required.add(REQUIRE[plan['requirement']][2])
    missing=required-kinds.keys()
    if missing:
        raise Stop('failed','missing_artifacts: '+','.join(sorted(missing)))
    if previous_state and Path(previous_state).resolve()==Path(kinds['monitor_state']):
        raise Stop('failed','state_not_versioned')
    d=result['diagnostics']
    if d.get('valid_pixels')==0 or d.get('monitoring_ready') is False:
        raise Stop('needs_review','no_valid_pixels_or_monitor_not_ready')
    if tool in (POINT,AUTO) and d.get('mode')!=('single_point' if tool==POINT else 'automatic'):
        raise Stop('failed','wrong_query_mode')
    return kinds


def run_adaptive(bridge,llm,question,*,before=None,after=None,manifest=None,update=None,state=None,
                 confirm_alignment=False,max_calls=6,dataset_id='',intent=None,guided=False):
    """Run one task. Supply either a planner or a trusted, already authorized intent."""
    trace=dict(status='failed',max_calls=max_calls,stages=[],decisions=[],deliveries=[],
               planner='explicit' if intent is not None else 'llm',question=question,
               alignment_confirmed=confirm_alignment)
    output=str(bridge.run_dir/'artifacts')

    def invoke(tool,args):
        if len(trace['stages'])>=max_calls:
            raise Stop('budget_exhausted','call_budget_exhausted')
        if tool not in bridge.tools:
            raise Stop('unsupported','tool_unavailable: '+tool)
        args=dict(args,output_dir=output)
        Draft202012Validator(bridge.tools[tool]['input_schema']).validate(args)
        record=bridge.invoke(tool,args)
        trace['stages'].append(dict(tool=tool,ok=record['ok'],error=record.get('error'),
                                    seconds=record.get('elapsed_seconds')))
        if not record['ok']:
            raise Stop('failed',record.get('error') or 'tool_failed')
        return record

    def execute():
        paths={k:str(Path(p).resolve()) for k,p in dict(image_before=before,image_after=after,
               analysis_manifest=manifest,update_manifest=update,state_path=state).items() if p}
        if not paths or not all(Path(p).is_file() for p in paths.values()):
            raise Stop('needs_input','missing_input_files')
        metadata={'provided':sorted(paths)}
        for k in ('analysis_manifest','update_manifest'):
            if k in paths:
                try:
                    obj=json.loads(Path(paths[k]).read_text(encoding='utf-8-sig'))
                except ValueError:
                    raise Stop('needs_input','invalid_manifest')
                if not isinstance(obj,dict):
                    raise Stop('needs_input','invalid_manifest')
                metadata[k]=sorted(set(obj)&{'before','after','point','registration','series_path',
                                             'event_date','observations','as_of','sensor','bands'})
        plan=intent if intent is not None else plan_goal(llm,question,metadata,guided=guided)
        if guided:
            trace['guidance'] = {'goal': 'bound' if intent is not None else 'product_guide',
                                 'selection': 'standard'}
        trace['intent']=plan
        operations=steps(plan)
        trace['plan']=operations
        if bool(before)!=bool(after) or (before and (manifest or update or state)):
            raise Stop('needs_input','provide_pair_or_manifest')
        if state and operations!=['update'] or update and 'update' not in operations:
            raise Stop('needs_input','unexpected_state_or_update')
        if len(operations)>1 and not (manifest and update) or operations==['update'] and (
                not state or bool(manifest)==bool(update)):
            raise Stop('needs_input','check_initialization_update_and_state')
        if max_calls<2*len(operations):
            raise Stop('budget_exhausted','insufficient_budget_for_plan')
        current=paths.get('state_path')
        state_hash=sha(current) if current else None
        for op in operations:
            if op=='update':
                args={'analysis_manifest':paths.get('update_manifest') or paths['analysis_manifest'],'state_path':current}
            elif manifest:
                args={'analysis_manifest':paths['analysis_manifest']}
            elif before and after:
                args={'image_before':paths['image_before'],'image_after':paths['image_after']}
            else:
                raise Stop('needs_input','input_missing_for_operation')
            checked=invoke(SELECT,dict(task_id=plan['task'],operation=op,dataset_id=dataset_id,
                                        available_tools=sorted(bridge.tools),**args))
            selection=checked['result']['diagnostics']
            candidates=shortlist(plan,op,selection,bridge.tools,confirm_alignment)
            if guided and before and selection.get('alignment_check_performed') is False:
                trace.update(geometry_verified=False, estimate_only=True)
            trace.setdefault('prechecks',[]).append(dict(operation=op,candidates=list(candidates),
                checks=[{k:c.get(k) for k in ('tool','status','reasons','missing_conditions','remaining_checks')}
                        for c in selection['candidates']]))
            if not candidates:
                viable=[c for c in selection['candidates'] if permitted(plan,op,c['tool'])]
                raise Stop('needs_input' if any(c['status'] in ('needs_input','incompatible','precheck_passed')
                           for c in viable) else 'unsupported','no_eligible_tool')
            evidence={e['path']:e['sha256'] for e in selection['input_evidence']}
            if current and op=='update':
                evidence[current]=state_hash
            features={}
            if len(candidates)>1 and before and 'rs_analyze_image_pair' in bridge.tools and (
                    max_calls-len(trace['stages'])>=2):
                profile=invoke('rs_analyze_image_pair',args)['result']['diagnostics']
                for phase in ('before','after'):
                    source=profile[phase]
                    if source['sha256']!=evidence.get(args['image_'+phase]):
                        raise Stop('failed','profile_input_mismatch')
                    features[phase]={k:v for k,v in source.get('features',{}).items()
                                     if isinstance(v,(int,float))}
            for attempt in range(2):
                scores = None
                if len(candidates)==1:
                    choice=dict(tool=next(iter(candidates)),reason='only_eligible_candidate')
                else:
                    if guided and before and not attempt:
                        try:
                            scores = scene_guidance.reference_scores(plan, candidates, selection)
                        except (OSError, ValueError, KeyError, TypeError):
                            raise Stop('needs_review', 'invalid_selection_reference')
                    prompt = '从合法候选中选一个工具。只输出JSON对象，字段tool和reason。无精度证据不得宣称最优。'
                    if scores:
                        trace['guidance'].update(selection='prior_prompt' if llm is not None else 'prior_rank',
                                                 reference_sha256=scene_guidance.REFERENCE_SHA256)
                        prompt += scene_guidance.history_prompt(scores)
                    if scores and llm is None:
                        # The stdio router has an approved intent, but no model credentials.
                        choice = dict(tool=max(scores, key=scores.get), reason='matched_historical_f1')
                    else:
                        choice=ask(llm,prompt,dict(task=plan['task'],requirement=plan['requirement'],
                                   candidates=candidates,priority=plan.get('priority','balanced'),
                                   features=features,previous_failed=attempt>0))
                tool=choice.get('tool')
                if not isinstance(tool,str) or tool not in candidates:
                    raise Stop('needs_review','invalid_candidate_choice')
                trace['decisions'].append(choice)
                if not all(evidence.get(p)==sha(p) for p in args.values()):
                    raise Stop('failed','inputs_changed_after_precheck')
                try:
                    record=invoke(tool,args)
                    if scores:
                        expected = next(c['checkpoint_id'] for c in selection['candidates']
                                        if c['tool'] == tool and c['status'] == 'precheck_passed')
                        actual = record['result'].get('provenance', {}).get('weight_sha256')
                        if actual != expected.split(':', 1)[1]:
                            raise Stop('needs_review', 'reference_checkpoint_mismatch')
                    files=verify(record,plan,tool,current if op=='update' else None)
                except Stop as exc:
                    if exc.status!='failed' or len(candidates)==1 or attempt:
                        raise
                    trace.setdefault('fallbacks',[]).append(dict(tool=tool,reason=str(exc)))
                    del candidates[tool]
                    continue
                trace['deliveries'].append(dict(tool=tool,artifacts=files,summary=record['result'].get('summary'),
                                                warnings=record['result'].get('warnings',[])))
                current=files.get('monitor_state')
                state_hash=sha(current) if current else None
                d=record['result']['diagnostics']
                if d.get('total_pixels') and d.get('changed_pixels') in (0,d['total_pixels']):
                    raise Stop('needs_review','uniform_prediction')
                break
        trace.update(status='completed',reason='required_artifacts_verified')
    try:
        execute()
    except Stop as exc:
        trace.update(status=exc.status,reason=str(exc))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ValidationError) as exc:
        trace.update(status='failed',reason=type(exc).__name__)
    trace['calls']=len(trace['stages'])
    (bridge.run_dir/'adaptive_result.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2),encoding='utf8')
    return trace
