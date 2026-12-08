"""External frozen pilot: fixed TinyCD, development-best fixed, rules and LLM."""
import argparse
from itertools import combinations
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from evaluation.core import aggregate, counts, read_json, sha256_file, write_json
from scripts.evaluate_building_selection import load_predictions, summarize
from agent_framework.building_policy_experiment import policy_row
from algorithms.domain_review import profile_pair


def reference_only(study,out):
    """Determine the baseline before opening any new evaluation label."""
    scores=[]; references=[]
    for name,spec in study['models'].items():
        report=read_json(out/f'{name}.json')
        if report['study_sha256']!=sha256_file(out/'study.json'):raise ValueError('Study changed')
        by_key={(r['dataset_id'],r['id']):r for r in report['rows']}
        for domain in sorted({r['dataset_id'] for r in study['samples']}):
            selected=[]; seconds=[]
            for sample in study['samples']:
                if sample['role']!='reference' or sample['dataset_id']!=domain:continue
                row=by_key[(domain,sample['id'])]
                if sha256_file(sample['files']['label'])!=sample['sha256']['label'] or sha256_file(row['mask'])!=row['mask_sha256']:
                    raise ValueError('Reference changed')
                label=np.asarray(Image.open(sample['files']['label']))
                mask=np.asarray(Image.open(row['mask']))
                valid=label!=255 if domain=='valaiscd' else np.ones(label.shape,bool)
                selected.append(counts(mask[valid]!=0,label[valid]==sample['foreground']))
                seconds.append(row['inference_seconds'])
            value=aggregate(selected)
            scores.append({'tool':spec['tool'],'dataset_id':domain,'reference':value,'reference_count':len(selected)})
            references.append({'tool':spec['tool'],'dataset_id':domain,'metrics':value,'mean_inference_seconds':sum(seconds)/len(seconds)})
    return scores,references


def freeze_selection(scores, references, study, out):
    tools=[s['tool'] for s in study['models'].values()]
    global_scores=[{'tool':tool,'macro_reference_f1':sum(r['reference']['f1'] for r in scores if r['tool']==tool)/2,
        'mean_reference_seconds':sum(r['mean_inference_seconds'] for r in references if r['tool']==tool)/2} for tool in tools]
    global_scores.sort(key=lambda r:(-r['macro_reference_f1'],r['mean_reference_seconds'],r['tool']))
    result={'study_sha256':sha256_file(out/'study.json'),'selection_uses':'Only reference-role labels and measurements',
        'global_best':global_scores[0]['tool'],'global_ranking':global_scores,
        'per_domain':{d:[r['tool'] for r in sorted((r for r in references if r['dataset_id']==d),key=lambda r:(-r['metrics']['f1'],r['mean_inference_seconds'],r['tool']))]
                      for d in sorted({s['dataset_id'] for s in study['samples']})},
        'rules':'Native RGB input gate; highest domain-reference F1; up to one secondary for all-background/all-foreground; keep triggered candidates for manual review',
        'reference_floor':study['reference_f1_floor'],
        'floor_scope':'0.0 enables research comparison of all measured candidates, not a production confidence threshold',
        'acceptance_contract':'Unchanged from prior comparison, including all-background manual review',
        'scores_used':[{k:r[k] for k in ('tool','dataset_id','reference','reference_count')} for r in scores]}
    target=out/'selection_freeze.json'
    if target.exists() and read_json(target)!=result:raise ValueError('Frozen selection changed')
    write_json(target,result)
    return result


def offline(study,predictions,references,selection,out):
    rows=[]; profiles=[]
    for sample in study['samples']:
        if sample['role']!='evaluation':continue
        key=sample['dataset_id'],sample['id']
        start=perf_counter(); profile=profile_pair(sample['files']['before'],sample['files']['after']); seconds=perf_counter()-start
        gate=profile['compatible_rgb_pair'] and profile['alignment']['status'] not in ('misaligned','refused')
        ranking=selection['per_domain'][key[0]]
        for name,tool in [('fixed_tinycd',study['fixed_tool']),('fixed_development_best',selection['global_best'])]:
            value=predictions[tool][key]
            row=policy_row(sample,name,tool,value if gate else None,int(gate),value['inference_seconds'] if gate else 0,seconds,'fixed_model' if gate else 'input_check_failed')
            rows.append(row)
        primary=ranking[0]; first=predictions[primary][key]
        accepted=gate and 0<first['predicted_pixels']<first['total_pixels']
        calls=int(gate); cost=first['inference_seconds'] if gate else 0
        if gate and not accepted:
            calls+=1; cost+=predictions[ranking[1]][key]['inference_seconds']
        rows.append(policy_row(sample,'reference_rules',primary,first if accepted else None,calls,cost,seconds,
                              'nondegenerate_primary' if accepted else 'degenerate_primary_requires_review' if gate else 'input_check_failed'))
        profiles.append({'dataset_id':key[0],'id':key[1],'profile':profile,'seconds':seconds,
            'route':{'candidates':[{'tool':tool,'status':'measured_candidate' if gate else 'input_incompatible'} for tool in ranking]}})
    write_json(out/'rule_profiles.json',profiles)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args(); out=args.output.resolve(); study=read_json(out/'study.json')
    for name,spec in study['models'].items():
        if not (out/f'{name}.json').exists():
            subprocess.run([str(ROOT/f"mcp_services/{spec['runtime_service']}/.venv/Scripts/python.exe"),
                str(ROOT/'scripts/evaluate_building_selection.py'),'--worker',name,'--output',str(out)],cwd=ROOT,check=True,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    development_scores,development_references=reference_only(study,out)
    selection=freeze_selection(development_scores,development_references,study,out)
    # Opening target labels and producing target scores starts after this freeze.
    predictions,references=load_predictions(out,study)
    scores=read_json(out/'candidate_scores.json')
    assert all(next(d['reference'] for d in development_scores if d['tool']==r['tool'] and d['dataset_id']==r['dataset_id'])==r['reference'] for r in scores)
    rows=offline(study,predictions,references,selection,out)
    write_json(out/'offline_rows.json',rows)
    if args.live:
        comparisons={}
        for sample in study['samples']:
            if sample['role']!='evaluation':continue
            key=sample['dataset_id'],sample['id']
            for first,second in combinations(sorted(predictions),2):
                comparisons[__import__('json').dumps([*key,first,second])]=int(np.count_nonzero(predictions[first][key]['prediction']!=predictions[second][key]['prediction']))
        serial={tool:[{k:v for k,v in row.items() if k!='prediction'} for row in values.values()] for tool,values in predictions.items()}
        write_json(out/'llm_input.json',{'predictions':serial,'references':references,'comparisons':comparisons})
        subprocess.run([str(ROOT/'agent_runtime/.venv/Scripts/python.exe'),'-m','agent_framework.building_policy_experiment',str(out)],cwd=ROOT,check=True,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    live=None
    if (out/'llm_rows.json').exists():
        live=read_json(out/'llm_rows.json')
        if live['study_sha256']!=sha256_file(out/'study.json'):raise ValueError('LLM study differs')
        rows.extend(live['rows'])
    # Audit every attempted primary, including rejected masks. Never silently
    # treat a manual case as correct or as a true negative.
    for row in rows:
        key=row['dataset_id'],row['id']; truth=predictions[study['fixed_tool']][key]
        row['label_positive_pixels']=truth['tp']+truth['fn']
        if row['strategy']=='llm_agent':
            record=read_json(out/'llm'/(key[0]+'-'+key[1])/'agent_result.json')
            successes=[r for r in record.get('invocations',[]) if r['ok'] and r['tool'] in predictions]
            primary=successes[0]['tool'] if successes else None
        else:primary=row['selected_tool'] if row['model_calls'] else None
        if primary:
            row['attempted_primary_tool']=primary
            row['attempted_primary_counts']={k:predictions[primary][key][k] for k in ('tp','fp','fn','tn')}
    summary=summarize(rows)
    actual_profiles={(p['dataset_id'],p['id']):p['profile'] for p in read_json(out/'rule_profiles.json')}
    for domain,strategies in summary.items():
        for name,entry in strategies.items():
            cases=[r for r in rows if r['dataset_id']==domain and r['strategy']==name]
            attempted=[r['attempted_primary_counts'] for r in cases if 'attempted_primary_counts' in r]
            entry['all_attempted_primary_count']=len(attempted)
            entry['all_attempted_primary_scores']=aggregate(attempted) if attempted else None
            entry['shared_gate_failures']=sum(not actual_profiles[(r['dataset_id'],r['id'])]['compatible_rgb_pair']
                or actual_profiles[(r['dataset_id'],r['id'])]['alignment']['status'] in ('misaligned','refused') for r in cases)
    write_json(out/'policy_rows.json',rows)
    write_json(out/'summary.json',{'study_sha256':sha256_file(out/'study.json'),'strategies':summary,
        'selection_freeze_sha256':sha256_file(out/'selection_freeze.json'),
        'live_llm':live['summary'] if live else None,'scope':study['scope'],
        'cost_scope':'Measured native image inference reused for policy comparison. LLM/API/replay measured separately. Model loading, data preparation and manual work excluded.',
        'precision_scope':'Common accepted-subset scores and all attempted-primary scores reported alongside coverage. Neither implies accuracy of manually reviewed cases.',
        'candidate_scores':'candidate_scores.json','training_audit':'training_source_audit.json'})
    print(out/'summary.json',flush=True)

if __name__=='__main__':main()
