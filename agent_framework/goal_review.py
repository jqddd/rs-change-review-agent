"""Image-aware task proposal followed by deterministic MCP input checks."""
import base64
import hashlib
import json
from pathlib import Path
from agent_framework.vision_scene import TASKS


def detector_gate(selection, tool, alignment_confirmed):
    row = next((r for r in selection['candidates'] if r['tool']==tool),None)
    if row is None:
        return {'allowed':False,'reason':'Selected tool does not implement the selected task'}
    if row['status']!='precheck_passed':
        return {'allowed':False,'reason':row['status'],
                'missing':row.get('missing_conditions',[]),'details':row.get('reasons',[])}
    if 'Independent alignment evidence' in row.get('remaining_checks',[]) and not alignment_confirmed:
        return {'allowed':False,'reason':'Caller alignment declaration or alignment verification required'}
    return {'allowed':True,'remaining_checks':row.get('remaining_checks',[])}


def run_goal_review(bridge, llm, question, before, after, *, confirm_alignment=False):
    trace = {'status':'needs_input','question':question,'proposal':None,'gate':None,
             'detection':None,'stages':[],'caller_confirmed_alignment':confirm_alignment}
    inputs = {'image_before':str(Path(before).resolve()),'image_after':str(Path(after).resolve())}
    if not all(Path(path).is_file() for path in inputs.values()):
        trace['reason'] = 'Both existing input images are required'
        return trace
    output = str((bridge.run_dir/'artifacts').resolve())

    def invoke(tool,arguments):
        record = bridge.invoke(tool,{**arguments,'output_dir':output})
        trace['stages'].append({'tool':tool,'ok':record['ok'],'error':record.get('error')})
        return record

    profile_record = invoke('rs_analyze_image_pair',inputs)
    if not profile_record['ok']:
        trace.update(status='failed',reason='Input profiling failed')
        return trace
    profile = profile_record['result']['diagnostics']
    profile_path = next(a['path'] for a in profile_record['result']['artifacts'] if a['kind']=='run_record')
    # Keep source paths and data identities out of the multimodal request.
    metadata = {phase:{key:profile[phase].get(key) for key in ('size','mode','dtype','crs')}
                for phase in ('before','after')}
    # The full inspector record contains nested local filenames and dataset identifiers.
    alignment = profile['alignment']
    measured = {k:alignment[k] for k in ('status','method','reason') if isinstance(alignment.get(k),str)}
    metadata['alignment'] = {'measured':measured,'caller_confirmed':confirm_alignment}
    catalog = [{'name':name,'description':entry['description'],'input_schema':entry['input_schema']}
               for name,entry in bridge.tools.items() if name not in
               {'rs_analyze_image_pair','rs_select_change_tools'}]
    content = [{'type':'text','text':question+'\nVerified file metadata: '+json.dumps(metadata,ensure_ascii=False)}]
    for phase,key in (('before','image_before'),('after','image_after')):
        data = Path(inputs[key]).read_bytes()
        if hashlib.sha256(data).hexdigest()!=profile[phase]['sha256']:
            trace['reason'] = 'Input changed after profiling'
            return trace
        mime = 'image/png' if data.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg' if data.startswith(b'\xff\xd8\xff') else None
        if mime is None or len(data)>8*1024**2:
            trace['reason'] = 'Vision review currently accepts PNG/JPEG up to8MiB per image'
            return trace
        content.extend([{'type':'text','text':phase},
                        {'type':'image_url','image_url':{'url':'data:'+mime+';base64,'+base64.b64encode(data).decode('ascii')}}])
    system = '''根据用户明确目标、实际双期影像及文件元数据推荐一个已注册检测工具。
工具输入契约如下。仅输出JSON，字段task_id(T01至T18)、preferred_tool(精确工具名)、reason(简短中文)。
以用户关注目标为准。输入是否满足工具要求由后续程序核验。不要推断数据集身份或编造精度证据。
用户目标含糊时输出task_id为unknown、preferred_tool为null，并在reason中询问关注对象。
任务编号定义：
''' + json.dumps(TASKS,ensure_ascii=False) + '\n工具目录：' + json.dumps(catalog,ensure_ascii=False)
    try:
        raw = llm.chat([{'role':'system','content':system},{'role':'user','content':content}])
        trace['model_response'] = raw
        text = raw.strip()
        if text.startswith('```json') and text.endswith('```'):
            text = text[7:-3].strip()
        proposal = json.loads(text)
        if isinstance(proposal,dict) and proposal.get('task_id')=='unknown' and proposal.get('preferred_tool') is None:
            trace.update(proposal=proposal,reason=proposal.get('reason','Please specify the analysis target'))
            return trace
        if not isinstance(proposal,dict) or proposal.get('task_id') not in {f'T{i:02d}' for i in range(1,19)}:
            raise ValueError('Invalid task proposal')
        if proposal.get('preferred_tool') not in bridge.tools:
            raise ValueError('Unregistered proposed tool')
        trace['proposal'] = proposal
    except Exception as exc:
        trace.update(status='failed',reason='Model proposal failed',error_type=type(exc).__name__)
        return trace
    selection_record = invoke('rs_select_change_tools',{
        'task_id':proposal['task_id'],'available_tools':list(bridge.tools),'profile_path':profile_path})
    if not selection_record['ok']:
        trace.update(status='failed',reason='Contract precheck failed')
        return trace
    trace['selection'] = selection_record['result']['diagnostics']
    gate = detector_gate(trace['selection'],proposal['preferred_tool'],confirm_alignment)
    trace['gate'] = gate
    if not gate['allowed']:
        trace['reason'] = gate['reason']
        return trace
    for phase,key in (('before','image_before'),('after','image_after')):
        if hashlib.sha256(Path(inputs[key]).read_bytes()).hexdigest()!=profile[phase]['sha256']:
            trace['reason'] = 'Input changed after contract check'
            return trace
    detected = invoke(proposal['preferred_tool'],inputs)
    trace['detection'] = detected
    trace.update(status='completed' if detected['ok'] else 'failed',
                 reason='Detection tool executed' if detected['ok'] else 'Detection tool rejected input or failed')
    return trace
