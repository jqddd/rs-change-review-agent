"""Optional, bounded second opinion on uniform binary RGB predictions."""
from pathlib import Path
import json

from jsonschema import Draft202012Validator, ValidationError
from agent_framework.adaptive import SELECT, Stop, run_adaptive, sha, shortlist, verify

COMPARE = 'rs_compare_predictions'
PEERS = {
    'T01': ('rs_tinycd_detect_buildings', 'rs_tinycd_whu_detect_buildings'),
    'T03': ('rs_changeformer_detect_mixed_changes', 'rs_bifa_sysu_detect_changes'),
}


def review_uniform(bridge, trace, records):
    """Append evidence without promoting an unvalidated peer prediction to a final mask."""
    if (trace.get('status'),trace.get('reason')) != ('needs_review','uniform_prediction'):
        return trace
    plan = trace['intent']
    if plan.get('task') not in PEERS or plan.get('operation') != 'detect':
        return trace
    if 'review' in trace:
        return trace
    review = trace['review'] = dict(state='skipped', action='retain_primary_for_review')

    def invoke(tool, **kwargs):
        if trace['calls'] >= trace['max_calls']:
            raise Stop('budget_exhausted','review_budget')
        args = dict(kwargs, output_dir=str(bridge.run_dir/'artifacts'))
        Draft202012Validator(bridge.tools[tool]['input_schema']).validate(args)
        item = bridge.invoke(tool,args)
        trace['stages'].append(dict(tool=tool,ok=item['ok'],error=item.get('error'),
                                    seconds=item.get('elapsed_seconds')))
        trace['calls'] += 1
        if item['tool'] != tool or not item['ok']:
            raise Stop('failed','review_call_failed')
        return item

    try:
        if trace['max_calls'] - trace['calls'] < 2:
            review['reason']='reserve_two_calls'
            return trace
        if COMPARE not in bridge.tools:
            review['reason']='comparison_unavailable'
            return trace
        if not records or [r['tool'] for r in records] != [s['tool'] for s in trace['stages']]:
            raise Stop('failed','stage_mismatch')
        checked, = [r for r in records if r['tool']==SELECT and r['ok']]
        primary = records[-1]
        delivery, = trace['deliveries']
        if not primary['ok'] or primary['tool']!=delivery['tool']:
            raise Stop('failed','unbound_primary')
        masks=verify(primary,plan,primary['tool'])
        if masks!=delivery['artifacts']:
            raise Stop('failed','primary_artifact_mismatch')
        selection=checked['result']['diagnostics']
        options=shortlist(plan,'detect',selection,bridge.tools,trace['alignment_confirmed'])
        if primary['tool'] not in options:
            raise Stop('failed','unapproved_primary')
        used={r['tool'] for r in records}
        peer=next((t for t in PEERS[plan['task']] if t in options and t not in used),None)
        if not peer:
            review['reason']='no_eligible_peer'
            return trace
        inputs={k:primary['arguments'][k] for k in ('image_before','image_after')}
        evidence={e['path']:e['sha256'] for e in selection['input_evidence']}
        if any(checked['arguments'].get(k)!=v or evidence.get(v)!=sha(v) for k,v in inputs.items()):
            raise Stop('failed','source_mismatch')
        d=primary['result']['diagnostics']
        n=d['total_pixels']
        if n!=256*256 or d['changed_pixels'] not in (0,n):
            raise Stop('failed','unexpected_initial_mask')
        review.update(peer=peer,primary_pixels=d['changed_pixels'])
        second=invoke(peer,**inputs)
        files=verify(second,plan,peer)
        first=masks['mask_label']
        other=files['mask_label']
        if first==other or any(sha(v)!=evidence[v] for v in inputs.values()):
            raise Stop('failed','inconsistent_review_inputs')
        verify(primary,plan,primary['tool'])
        comparison=invoke(COMPARE,first_mask=first,second_mask=other)
        verify(primary,plan,primary['tool'])
        verify(second,plan,peer)
        diff, = [a['path'] for a in comparison['result']['artifacts'] if a['kind']=='disagreement']
        hashes={a['path']:a['sha256'] for a in comparison['verified_artifacts']}
        if hashes.get(diff)!=sha(diff):
            raise Stop('failed','invalid_disagreement_artifact')
        stats=comparison['result']['diagnostics']
        count=stats['disagreement_pixels']
        if stats['joint_valid_pixels']!=n or not 0<=count<=n:
            raise Stop('failed','invalid_comparison_grid')
        peer_pixels=count if not d['changed_pixels'] else n-count
        if second['result']['diagnostics'].get('changed_pixels',peer_pixels)!=peer_pixels:
            raise Stop('failed','pixel_count_mismatch')
        review.update(state='disagreement' if count else 'uniform_agreement',
                      peer_mask=other,peer_pixels=peer_pixels,disagreement_mask=diff,
                      disagreement_pixels=count,comparison=stats)
    except Stop as exc:
        review.update(state='failed',reason=str(exc))
    except (OSError,KeyError,IndexError,TypeError,ValueError,ValidationError,RuntimeError) as exc:
        review.update(state='failed',reason=type(exc).__name__)
    return trace


def run_reviewed(bridge,llm,question,**kwargs):
    start=len(bridge.invocations)
    trace=run_adaptive(bridge,llm,question,**kwargs)
    review_uniform(bridge,trace,bridge.invocations[start:])
    if 'review' in trace:
        (bridge.run_dir/'adaptive_result.json').write_text(
            json.dumps(trace,ensure_ascii=False,indent=2),encoding='utf8')
    return trace
