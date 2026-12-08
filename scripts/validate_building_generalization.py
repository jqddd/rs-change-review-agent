"""Recompute all transfer-screen scores and validate common grids and provenance."""
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from evaluation.core import aggregate,counts,read_json,sha256_file,write_json
from scripts.evaluate_building_generalization import BASE,OUT,CORE,fingerprints,truth


def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    study=read_json(OUT/'study.json'); summary=read_json(OUT/'summary.json')
    digest=sha256_file(OUT/'study.json')
    require(summary['study_sha256']==digest,'Study changed')
    require(set(study['order'])==set(study['profiles'])==set(summary['profiles'])==set((*CORE,'changer','anychange')),
            'Candidate list differs')
    require(study['baseline_study_sha256']==sha256_file(BASE/'study.json')
            and study['baseline_validation_sha256']==sha256_file(BASE/'validation.json'),'Baseline changed')
    samples=study['samples']; checked={}; result={}
    require(Counter(s['dataset_id'] for s in samples)=={'levir':64,'whu':64,'s2looking':64,'valaiscd':64},'Common cohort differs')
    require(len({(s['dataset_id'],s['id']) for s in samples})==256,'Duplicate test identity')
    baseline_audit=read_json(BASE/'validation.json')
    require(sha256_file(ROOT/'configs/agent/domain-routing-evidence.json')==baseline_audit['default_routing_evidence']['sha256'],
            'Production routing references changed')
    regression=read_json(OUT/'registry-regression.json')
    require(regression['passed'] and regression['tests_run']==13,'Registry/routing regressions failed')
    for sample in samples:
        for phase,path in sample['files'].items():
            require(sha256_file(path)==sample['sha256'][phase],'Sample bytes changed')
            with Image.open(path) as image:
                require(image.size==(256,256),'Sample is not native256')
                if phase!='label':require(image.mode=='RGB','RGB channel order changed')
        if sample['dataset_id'] in ('levir','s2looking'):
            for phase,path in sample['source_files'].items():
                if path not in checked:
                    require(sha256_file(path)==sample['source_sha256'][phase],'Parent bytes changed')
                    checked[path]=sample['source_sha256'][phase]
                with Image.open(path) as parent,Image.open(sample['files'][phase]) as crop:
                    require(parent.size==(1024,1024),'Source parent size differs')
                    require(np.array_equal(np.asarray(parent.crop(sample['crop_box'])),np.asarray(crop)),
                            'Shared crop does not match its real parent; resizing forbidden')
    for name in study['order']:
        profile=study['profiles'][name]; directory=OUT/name
        identity=read_json(directory/'identity.json'); data=read_json(directory/'summary.json')
        rows=read_json(directory/'rows.json')
        require(data==summary['profiles'][name] and data['identity']==identity,'Consolidation differs')
        require(identity['study_sha256']==digest and identity['weights']==profile['weights']
                and identity['implementation_files']==fingerprints(name,profile),'Implementation identity changed')
        for weight in profile['weights']:
            require(sha256_file(ROOT/weight['path'])==weight['sha256'],'Weight bytes changed')
        expected=[s for s in samples if s['dataset_id'] not in profile.get('unsupported_domains',[])]
        require(len(rows)==len(expected),'Prediction coverage differs')
        reused=0; parent_keys=set()
        baseline={(r['dataset_id'],r['id']):r for r in read_json(BASE/name/'rows.json')} if name in CORE else {}
        for row,sample in zip(rows,expected):
            key=(sample['dataset_id'],sample['id'])
            require((row['dataset_id'],row['id'])==key,'Sample order changed')
            require(sha256_file(row['mask'])==row['mask_sha256'],'Mask bytes changed')
            with Image.open(row['mask']) as image:mask=np.asarray(image)
            target,valid=truth(sample)
            require(mask.shape==target.shape and mask.dtype==np.uint8 and np.isin(mask,(0,1)).all(),'Mask encoding differs')
            score=counts(mask[valid],target[valid])
            require(all(row[k]==v for k,v in score.items()),'Per-image score differs')
            if row['origin']=='audited_baseline_prediction_reuse':
                require(key in baseline,'Unexpected baseline identity')
                source=baseline[key]
                require(sha256_file(source['mask'])==source['mask_sha256'],'Baseline prediction changed')
                with Image.open(source['mask']) as image:
                    require(np.array_equal(mask,np.asarray(image)),'Reused baseline mask differs')
                reused+=1
            if name=='changer':
                require(sha256_file(row['parent_mask'])==row['parent_mask_sha256'],'Changer whole-parent mask changed')
                with Image.open(row['parent_mask']) as image:full=np.asarray(image)
                x0,y0,x1,y1=sample['crop_box']
                require(full.shape==(1024,1024) and np.array_equal(full[y0:y1,x0:x1],mask),'Changer crop mapping differs')
                parent_keys.add((sample['dataset_id'],sample['source_group']))
        for domain,score in data['scores'].items():
            group=[r for r in rows if r['dataset_id']==domain]
            require(len(group)==64 and aggregate(group)==score,'Domain summary differs')
        external={d:s for d,s in data['scores'].items() if d!=profile['trained_on'] and not (name=='mci' and d=='levir')}
        require(data['external_domains']==list(external)
                and data['external_macro_f1']==float(np.mean([s['f1'] for s in external.values()]))
                and data['external_worst_f1']==min(s['f1'] for s in external.values()),'External scope differs')
        result[name]={'sample_count':len(rows),'reused_predictions':reused,'new_crop_predictions':len(rows)-reused,
                      'new_full_parent_predictions':len(parent_keys),'scores':data['scores'],
                      'rows_sha256':sha256_file(directory/'rows.json'),'summary_sha256':sha256_file(directory/'summary.json')}
        print(name,'scores, input grids and identities verified',flush=True)
    require(sum(v['sample_count'] for v in result.values())==2176,'Total crop prediction count differs')
    write_json(OUT/'validation.json',{'passed':True,'study_sha256':digest,'profiles':result,
        'crop_predictions':2176,'scope':'Saved-mask scoring, exact weights, code versions, common crops and native-parent mapping. Not a fresh blind test, calibrated deployment acceptance or proof of universal generalization.',
        'registry_and_routing_regressions_passed':13,
        'anychange_scope':'Offline RGB-array backend benchmark: grid32 is outside current MCP grid<=16 contract; georeference was not fabricated for PNG benchmark inputs. Does not certify a callable MCP grid32 policy.',
        'production_routing_changed':False,'new_routing_reference_entries':0})
    print(OUT/'validation.json',flush=True)


if __name__=='__main__':main()
