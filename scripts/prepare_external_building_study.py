"""Freeze source-disjoint external building patches before computing new scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from io import BytesIO
import sys
from zipfile import ZipFile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
import requests
from evaluation.core import digest_json, read_json, sha256_file, write_json
from scripts.prepare_labelled_change_pairs import archive_pairs, save_pair, S2_ARCHIVE, S2_BYTES
from scripts.prepare_valais_review import extract_member, remote_bytes, REVISION, BASE, prepare_split


def order(keys, domain):
    return sorted(keys, key=lambda key: digest_json(["external-building-v1", domain, key]))


class ZipTailView:
    """Keep original virtual offsets, including ZIP64 locator validation."""
    def __init__(self, data, total_size):
        self.buffer = BytesIO(data)
        self.base = total_size-len(data)
    def seek(self, offset, whence=0):
        self.buffer.seek(offset-self.base if whence==0 else offset, whence)
        return self.tell()
    def tell(self): return self.base+self.buffer.tell()
    def read(self, size=-1): return self.buffer.read(size)


def tail_members(path, size):
    with ZipFile(ZipTailView(path.read_bytes(), size)) as archive:
        return archive.infolist()


def crop_pair(row, out, role, count=2):
    """Select windows by source identity only; never select from positive labels."""
    cells = order(list(range(16)), row['source_id'])[:count]
    result = []
    for cell in cells:
        x, y = (cell % 4)*256, (cell // 4)*256
        identifier = f"scene-{row['source_id']}-cell-{cell}"
        paths = {}
        for key in ('before', 'after', 'label'):
            if sha256_file(row['files'][key]) != row['sha256'][key]:
                raise ValueError('Source image changed')
            path = out / f'{identifier}-{key}.png'
            with Image.open(row['files'][key]) as image:
                if image.size != (1024, 1024):
                    raise ValueError('Expected unscaled S2Looking 1024 scene')
                image.crop((x, y, x+256, y+256)).save(path)
            paths[key] = str(path.resolve())
        result.append({'dataset_id': 's2looking', 'id': identifier, 'role': role,
            'source_group': row['source_id'], 'files': paths,
            'sha256': {key:sha256_file(path) for key,path in paths.items()},
            'foreground': 1, 'crop_box': [x,y,x+256,y+256],
            'source_sha256': row['sha256'], 'source_files': row['files']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out/'study.json').exists():
        raise ValueError('An existing frozen study must not be overwritten')
    prior = ROOT/'reports/building-selection-20261207/seven-candidates-v1'
    old = read_json(prior/'study.json')
    # Enumerate all previously prepared S2Looking manifests, not only the last run.
    history = list((ROOT/'RS-Dataset/S2Looking').glob('*/manifest.json'))
    seen = {r['source_id'] for p in history for r in read_json(p)['pairs']}
    old_index = read_json(ROOT/'RS-Dataset/S2Looking/annotated-test-48/manifest.json')
    refs = sorted(old_index['pairs'], key=lambda r:digest_json(['external-ref-v1',r['source_id']]))[:16]
    directory = ROOT/'RS-Dataset/S2Looking'
    tail = directory/'s2looking-directory.bin'
    pairs = archive_pairs(tail_members(tail, S2_BYTES))
    selected = order(set(pairs)-seen, 's2looking')[:32]
    if len(selected)!=32:
        raise ValueError('Insufficient untested source scenes')
    raw_dir = out/'source-scenes'; raw_dir.mkdir(exist_ok=True)
    plan = {'created_before_new_scores': True, 'historically_seen_s2looking_source_ids':sorted(seen),
        'reference_s2looking_source_ids':[r['source_id'] for r in refs],
        'test_s2looking_source_ids':selected, 'test_valais_region':'Sion',
        'sampling':'Fixed hash ordering of source IDs and windows, independent of labels',
        'sources': {'s2looking':'https://github.com/S2Looking/Dataset',
            'valais':BASE+'/tree/'+REVISION},
        'scope':'Declared checkpoint task-training sources differ. Exact upstream training image and geographic lists are unavailable; no absolute image-overlap guarantee. S2Looking scene holdout, geographic holdout unverified. Valais Sion geographic holdout from previous Sierre/Martigny experiments.'}
    write_json(out/'sampling_plan.json',plan)
    def fetch(key):
        infos = [pairs[key][role] for role in ('before','after','label')]
        data=[]
        for info in infos:
            cached=raw_dir/('member-'+digest_json(info.filename)+'.bin')
            if cached.exists() and zlib.crc32(cached.read_bytes())==info.CRC:
                content=cached.read_bytes()
            else:
                content=extract_member(info,info.header_offset,
                                       S2_BYTES,S2_ARCHIVE,None,max_member_bytes=16_000_000)
                cached.write_bytes(content)
            data.append(content)
        row=save_pair(raw_dir, 'source-'+key, data,1024,key)
        row['archive_crc32']={role:f'{info.CRC:08x}' for role,info in zip(('before','after','label'),infos)}
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:
        tests=list(pool.map(fetch,selected))
    patches=out/'patches'; patches.mkdir(exist_ok=True)
    samples=[crop for role,values in [('reference',refs),('evaluation',tests)]
             for row in values for crop in crop_pair(row,patches,role)]
    # Sion is in the publisher's train archive. None of our seven checkpoints
    # was task-trained on ValaisCD, and this project has not used Sion before.
    response=requests.get('https://huggingface.co/api/datasets/EPFL-ECEO/ValaisCD/tree/'+REVISION,timeout=30)
    response.raise_for_status()
    metadata=next(r for r in response.json() if r['path']=='train.zip')
    write_json(out/'valais_train_release.json',metadata)
    size=metadata['size']; train_url=f'{BASE}/resolve/{REVISION}/train.zip?download=true'
    tail_size=2**22; train_tail=out/'valais-train-directory.bin'
    if not train_tail.exists():
        train_tail.write_bytes(remote_bytes(train_url,size-tail_size,size-1,size,None))
    infos=tail_members(train_tail,size)
    members={}
    for info in infos:
        match=re.fullmatch(r'train/(2017|2023|labels)/(\d+)\.tif',info.filename)
        if match: members.setdefault(match[2],{})[match[1]]=info
    identifiers=order([k for k,v in members.items() if set(v)=={'2017','2023','labels'}],'valais-sion')[:64]
    if len(identifiers)!=64: raise ValueError('Unexpected Sion archive layout')
    write_json(out/'sion_test_ids.json',identifiers)
    def valais(key):
        paths={}
        for folder,phase in [('2017','before'),('2023','after'),('labels','label')]:
            info=members[key][folder]; raw=patches/f'sion-{key}-{phase}.tif'
            if not raw.exists() or zlib.crc32(raw.read_bytes())!=info.CRC:
                raw.write_bytes(extract_member(info,info.header_offset,size,train_url,None))
            path=raw.with_suffix('.png')
            with Image.open(raw) as image:
                if image.size!=(256,256):raise ValueError('Unexpected Sion grid')
                image.save(path)
            paths[phase]=str(path)
        return {'dataset_id':'valaiscd','id':'sion-'+key,'role':'evaluation','source_group':'Sion',
            'files':paths,'sha256':{k:sha256_file(v) for k,v in paths.items()},'foreground':1}
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples.extend(pool.map(valais,identifiers))
    for row in old['samples']:
        if row['dataset_id']=='valaiscd' and row['role']=='reference': samples.append(row)
    reference_groups={r['source_group'] for r in samples if r['dataset_id']=='s2looking' and r['role']=='reference'}
    test_groups={r['source_group'] for r in samples if r['dataset_id']=='s2looking' and r['role']=='evaluation'}
    assert not (reference_groups & test_groups) and not (test_groups & seen)
    old_pixels={(r['sha256']['before'],r['sha256']['after']) for r in old['samples']}
    old_pixels.update((r['sha256']['before'],r['sha256']['after']) for p in history for r in read_json(p)['pairs'])
    assert not any((r['sha256']['before'],r['sha256']['after']) in old_pixels for r in samples if r['role']=='evaluation')
    assert len(samples)==184
    study={**old,'samples':samples,'created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'scope':plan['scope']+' External pilot, 64 crops from 32 new S2Looking scenes and 64 new Sion tiles. No claim of exhaustive geographic or pretraining decontamination.',
        'reference_f1_floor':0.0,
        'reference_policy':'Prior-domain reference measurements allow provisional research inference at F1 floor 0.0. No production recommendation or accuracy guarantee. All-background review rule unchanged to isolate data/baseline changes.',
        'reference_sources':[{'path':str(p),'sha256':sha256_file(p)} for p in history],
        'sources':[{'path':str(out/'sampling_plan.json'),'sha256':sha256_file(out/'sampling_plan.json')}],
        'external_trial':True,
        'test_access_policy':'All seven native predictions may be scored after policy freeze; no target scores/labels supplied to LLM. No tuning after unblinding.'}
    write_json(out/'study.json',study)
    write_json(out/'training_source_audit.json',{'checkpoints':[{ 'name':name,'model_id':s['model_id'],
        'declared_task_training':{'tinycd':'LEVIR-CD','tinycd_whu':'WHU-CD','snunet':'LEVIR-CD (Open-CD C16)',
        'bit':'LEVIR-CD','changeformer':'LEVIR-CD','mci':'LEVIR-MCI (LEVIR lineage)','ddpm_cd':'LEVIR-CD'}[name],
        'weights':s['weights'], 'exact_training_image_audit':'unavailable',
        'upstream_evidence':read_json(ROOT/'configs/registry/models.json')[s['model_id']].get('evidence_urls',[])} for name,s in old['models'].items()],
        'excluded_final_data':['LEVIR-CD','LEVIR-CC','LEVIR-MCI','WHU-CD (TinyCD-WHU training source)'],
        'test_domains':['S2Looking new source scenes','ValaisCD Sion (publisher train partition, not used to train these checkpoints)'],
        'limits':plan['scope']})
    print(out/'study.json',flush=True)

if __name__=='__main__':main()
