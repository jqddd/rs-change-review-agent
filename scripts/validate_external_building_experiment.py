"""Audit the frozen external pilot without changing decisions or recommendations."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.core import read_json,sha256_file,write_json


def strings(value):
    if isinstance(value,str):yield value
    elif isinstance(value,dict):
        for v in value.values():yield from strings(v)
    elif isinstance(value,list):
        for v in value:yield from strings(v)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args(); out=args.directory.resolve()
    study=read_json(out/'study.json'); rows=read_json(out/'policy_rows.json')
    summary=read_json(out/'summary.json'); selection=read_json(out/'selection_freeze.json')
    live=read_json(out/'llm_rows.json'); plan=read_json(out/'sampling_plan.json')
    identity=sha256_file(out/'study.json')
    assert identity==summary['study_sha256']==selection['study_sha256']==live['study_sha256']
    assert sha256_file(out/'selection_freeze.json')==summary['selection_freeze_sha256']
    implementation=read_json(out/'implementation.json')
    expected_code=dict(implementation['files'])
    for change in implementation.get('reporting_corrections',[]):
        assert change['prior_sha256']==expected_code[change['file']]
        expected_code[change['file']]=change['final_sha256']
    assert all(sha256_file(ROOT/p)==expected for p,expected in expected_code.items())
    if (out/'native_stage_label_guard.json').exists():
        guard=read_json(out/'native_stage_label_guard.json')
        assert guard['restored'] and guard['selection_freeze_sha256']==sha256_file(out/'selection_freeze.json')
        assert Path(guard['original']).exists() and not Path(guard['held']).exists()
        assert sha256_file(guard['original'])==guard['sha256']
    assert len(study['samples'])==184 and len(rows)==512 and len(live['rows'])==128
    rule_rows={(r['dataset_id'],r['id']):r for r in rows if r['strategy']=='reference_rules'}
    agent_rows={(r['dataset_id'],r['id']):r for r in rows if r['strategy']=='llm_agent'}
    matching_policy_cases=sum(all(agent_rows[k].get(f)==rule_rows[k].get(f)
        for f in ('accepted','model_calls','attempted_primary_tool')) for k in agent_rows)
    assert len({(s['dataset_id'],s['id']) for s in study['samples']})==184
    for sample in study['samples']:
        assert all(sha256_file(path)==sample['sha256'][key] for key,path in sample['files'].items())
    ref_groups={r['source_group'] for r in study['samples'] if r['dataset_id']=='s2looking' and r['role']=='reference'}
    test_groups={r['source_group'] for r in study['samples'] if r['dataset_id']=='s2looking' and r['role']=='evaluation'}
    assert len(test_groups)==32 and not ref_groups&test_groups
    assert not test_groups&set(plan['historically_seen_s2looking_source_ids'])
    native_count=0
    for model in study['models']:
        report=read_json(out/f'{model}.json')
        assert report['study_sha256']==identity and len(report['rows'])==184
        assert all(sha256_file(row['mask'])==row['mask_sha256'] for row in report['rows'])
        native_count+=len(report['rows'])
    assert native_count==1288
    profiles={(p['dataset_id'],p['id']):p['profile'] for p in read_json(out/'rule_profiles.json')}
    for row in rows:
        assert row['model_calls']<=2
        p=profiles[(row['dataset_id'],row['id'])]
        assert not row['accepted'] or (p['compatible_rgb_pair'] and p['alignment']['status'] not in ('misaligned','refused'))
    for domain,strategies in summary['strategies'].items():
        expected=sum(not p['compatible_rgb_pair'] or p['alignment']['status'] in ('misaligned','refused')
                     for (d,_),p in profiles.items() if d==domain)
        assert all(value['shared_gate_failures']==expected for value in strategies.values())
    label_paths={s['files']['label'] for s in study['samples'] if s['role']=='evaluation'}
    event_states=Counter(); action_errors=[]; history_label_leaks=[]
    for sample in study['samples']:
        if sample['role']!='evaluation':continue
        record=read_json(out/'llm'/(sample['dataset_id']+'-'+sample['id'])/'agent_result.json')
        event_states.update(e['state'] for e in record.get('events',[]))
        action_errors.extend({'sample':sample['id'],'error':a.get('errmsg')} for a in record.get('actions',[]) if a.get('errmsg'))
        # Compare exact annotation paths against the agent's actual chat history.
        for value in strings(record.get('history',[])):
            if any(path in value or path.replace('\\','\\\\') in value for path in label_paths):
                history_label_leaks.append(sample['id'])
    assert not history_label_leaks
    reference_scores=read_json(out/'candidate_scores.json')
    ranking=sorted(study['models'].values(),key=lambda s:(
        -sum(r['reference']['f1'] for r in reference_scores if r['tool']==s['tool'])/2,
        next(r['mean_reference_seconds'] for r in selection['global_ranking'] if r['tool']==s['tool']),s['tool']))
    assert ranking[0]['tool']==selection['global_best']
    defaults=read_json(ROOT/'configs/agent/domain-routing-evidence.json')
    assert len(defaults['entries'])==4 and len(defaults['test_entries'])==2
    result={'passed':True,'scope':'Artifact, source split, selection, budget, input-gate and label-path exposure checks. No accuracy superiority or exhaustive upstream training decontamination claim.',
        'study_sha256':identity,'native_predictions':native_count,'policy_rows':len(rows),'llm_cases':len(live['rows']),
        'test_samples_per_domain':64,'s2looking_test_source_scenes':32,'s2looking_reference_source_scenes':16,
        'development_best_fixed':selection['global_best'],'test_label_paths_exposed_in_history':history_label_leaks,
        'execution_status':dict(Counter(c['execution_status'] for c in live['summary']['cases'])),
        'decision_parsing':dict(Counter(c['decision_parsing'] for c in live['summary']['cases'])),
        'llm_matches_rules_primary_acceptance_and_calls':matching_policy_cases,
        'primary_selection_contract_failures':sum(r['reason']=='selected_tool_has_no_matching_primary_call' for r in live['rows']),
        'tool_event_states':dict(event_states),'action_errors':action_errors,'production_defaults_modified':False,
        'upstream_training_image_audit':'Not available; declared task-training sources checked, exact image/geographic disjointness not established.'}
    write_json(out/'validation.json',result)
    print(out/'validation.json',flush=True)

if __name__=='__main__':main()
