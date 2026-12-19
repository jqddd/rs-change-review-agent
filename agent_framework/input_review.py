"""Optional Scene C input review before native RGB256 adaptive inference."""
import json
from pathlib import Path

from requests import RequestException
from agent_framework.adaptive import Stop, plan_goal, run_adaptive, sha, steps
from agent_framework.uniform_review import run_reviewed
from agent_framework.m3_window import prepare_window

GRID='rs_inspect_pair_grid'
QUALITY='rs_check_image_quality'
PROFILE='rs_analyze_image_pair'
REGISTER='rs_correct_image_registration'
TASKS={'T01','T02','T03','T05'}


def quality_issue(flags):
    if any(k.endswith('.low_texture_or_constant') for k in flags):
        return 'insufficient_texture'
    for phase in ('before','after'):
        relative=f'pair.{phase}_has_lower_gradient_metrics'
        if (relative in flags and f'{phase}.low_laplacian_variance_screening' in flags):
            return 'suspected_sharpness_loss'
    return None


def file_from(row,kind):
    path,=[a['path'] for a in row['result']['artifacts'] if a['kind']==kind]
    evidence={a['path']:a['sha256'] for a in row['verified_artifacts']}
    if evidence.get(path)!=sha(path):
        raise Stop('failed','input_artifact_mismatch')
    return path


def run_checked(bridge,llm,question,*,before,after,confirm_alignment=False,dataset_id='',
                max_calls=10,review_uniform=False,intent=None,m3_window=None,allow_m3_repair=False):
    """Run one planner, share the budget, and never send partial coverage to RGB tools."""
    stages=[]
    info={'caller_confirmed_alignment':confirm_alignment}
    result=dict(question=question,deliveries=[],decisions=[],status='failed')
    source={}
    out=bridge.run_dir/'artifacts'

    def check_files():
        if any(sha(p)!=v for p,v in source.items()):
            raise Stop('failed','input_changed_during_review')

    def call(tool,images):
        if len(stages)>=max_calls:
            raise Stop('budget_exhausted','input_review_budget')
        if tool not in bridge.tools:
            raise Stop('unsupported','missing_tool: '+tool)
        check_files()
        row=bridge.invoke(tool,{**images, "output_dir": str(out)})
        stages.append(dict(tool=tool,ok=row['ok'],seconds=row.get('elapsed_seconds'),error=row.get('error')))
        if not row['ok'] or row['tool']!=tool:
            raise Stop('failed','input_tool_failed: '+tool)
        check_files()
        return row

    def inspect(images,phase):
        details=info[phase]={}
        grid=call(GRID,images)['result']['diagnostics']
        details['same_grid_metadata']=grid['same_grid_metadata']
        for k in ('before','after'):
            meta=grid[k]
            if (meta['width'],meta['height'],meta['bands'],set(meta['dtype']))!=(256,256,3,{'uint8'}):
                raise Stop('needs_input','requires_native_rgb256')
            if meta['crs'] or any(n is not None for n in meta['nodata']):
                raise Stop('needs_input','requires_fully_valid_pixel_grid')
        if not grid['same_grid_metadata']:
            raise Stop('needs_input','grid_mismatch')
        quality=call(QUALITY,images)
        details['metrics']=file_from(quality,'quality_measurements')
        flags=quality['result']['diagnostics']['heuristic_flags']
        details['flags']=flags
        issue=quality_issue(flags)
        if issue:
            raise Stop('needs_review',issue)
        profile=call(PROFILE,images)['result']['diagnostics']
        for k in ('before','after'):
            if profile[k]['sha256']!=source[images['image_'+k]]:
                raise Stop('failed','profile_input_mismatch')
        details['alignment']=profile['alignment']
        return profile['alignment']['status']

    try:
        if not before or not after or not all(Path(p).is_file() for p in (before,after)):
            raise Stop('needs_input','missing_input_files')
        images=dict(image_before=str(Path(before).resolve()),image_after=str(Path(after).resolve()))
        source.update({path:sha(path) for path in images.values()})
        info['original']=images.copy()
        plan=intent if intent is not None else plan_goal(llm,question,{'provided':sorted(images)})
        result['intent']=plan
        steps(plan)
        if plan['task'] not in TASKS:
            raise Stop('unsupported','input_review_rgb256_tasks_only')
        if m3_window is not None:
            if confirm_alignment:
                raise Stop('needs_input','m3_window_requires_independent_verification')
            images, info['geometry'] = prepare_window(call, images, m3_window, out,
                                                      allow_repair=allow_m3_repair)
            if images is None:
                raise Stop('needs_review',info['geometry']['reason'])
            source.update(dict(zip((images['image_before'], images['image_after']),
                                   info['geometry']['verified_sha256'], strict=True)))
            source[info['geometry']['receipt']] = info['geometry']['receipt_sha256']
            check_files()
        status=inspect(images,'initial')
        if m3_window is not None and status != 'aligned':
            raise Stop('needs_review','geometry_profile_disagreement')
        if status=='misaligned':
            row=call(REGISTER,images)
            reg=row['result']['diagnostics']
            info['registration']=reg
            if reg['status'] not in ('registered','noop'):
                raise Stop('needs_review','registration_failed')
            info['valid_mask']=file_from(row,'valid_mask')
            info['registered_image']=file_from(row,'registered_image')
            if reg['direct_full_valid_detector_input'] is not True:
                raise Stop('needs_review','registration_created_partial_coverage')
            images['image_after']=info['registered_image']
            source[images['image_after']]=sha(images['image_after'])
            if inspect(images,'rechecked')!='aligned':
                raise Stop('needs_review','registration_recheck_inconclusive')
        elif status=='unknown':
            if not confirm_alignment:
                raise Stop('needs_input','alignment_not_confirmed')
            info['relied_on_caller']=True
        elif status!='aligned':
            raise Stop('needs_review','alignment_refused')
        remaining=max_calls-len(stages)
        if remaining<2:
            raise Stop('budget_exhausted','insufficient_detection_budget')
        check_files()
        info['accepted']=images
        runner=run_reviewed if review_uniform else run_adaptive
        result=runner(bridge,llm,question,before=images['image_before'],after=images['image_after'],
                      confirm_alignment=info.get('relied_on_caller',False),intent=plan,
                      dataset_id=dataset_id,max_calls=remaining)
        check_files()
    except Stop as exc:
        result.update(status=exc.status,reason=str(exc))
    except (KeyError,ValueError,TypeError,RuntimeError,OSError,RequestException) as exc:
        result.update(status='failed',reason=type(exc).__name__)
    result.update(input_review=info,planner='llm' if intent is None else 'explicit',
                  stages=stages+result.get('stages',[]),max_calls=max_calls)
    result['calls']=len(result['stages'])
    (bridge.run_dir/'adaptive_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result
