"""Prepare the author's small agricultural CSV as explicit two-stage point data.

No download or inference is performed by this helper. Supply the published
tutorials/datasets/3_crop_sentinel2.csv. This is an adapted standard six-band
demonstration, not an exact reproduction of the author's flexible-band tutorial.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, date
import hashlib
import json
from pathlib import Path

import numpy as np

REVISION = '80881ce265ef4f2cff7c58217223ea6ca2caac04'
URL = f'https://raw.githubusercontent.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/{REVISION}/tutorials/datasets/3_crop_sentinel2.csv'
BANDS = ['blue','green','red','nir','swir1','swir2']


def prepare(source_csv: Path, output: Path):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    grouped = {}
    invalid_clear = 0
    with source_csv.open(newline='',encoding='utf-8-sig') as stream:
        records = list(csv.DictReader(stream))
    for row in records:
        day = datetime.strptime(row['Tile'][:8], '%Y%m%d').date().toordinal()
        values = np.array([int(row[k]) for k in ('B2','B3','B4','B8','B11','B12')], dtype=np.int64)
        qa = 4 if int(row['QA60']) > 0 else 0
        if qa == 0 and np.any((values <= 0) | (values >= 10000)):
            qa = 255
            invalid_clear += 1
        grouped.setdefault(day, []).append((values, qa))
    dates, values, qa = [], [], []
    for day, observations in sorted(grouped.items()):
        eligible = [v for v,q in observations if q == 0]
        dates.append(day)
        values.append(np.rint(np.median(eligible,axis=0)).astype(np.int64) if eligible else observations[0][0])
        qa.append(0 if eligible else observations[0][1])
    dates, values, qa = np.array(dates,dtype=np.int64),np.array(values,dtype=np.int64),np.array(qa,dtype=np.int64)
    split = int(len(dates)*.72)
    policy = {'profile_id':'sccd-standard6-author-defaults-provisional-v1','calibrated':False,
        'minimum_clear_observations':24,'minimum_history_days':730,'p_cg':.99,'conse':6,
        'anomaly_pcg':.9,'predictability_pcg':.9,'state_intervaldays':30,'lam':20}
    policy_path = output/'policy.json'
    policy_path.write_text(json.dumps(policy,indent=2),encoding='utf-8')
    policy_hash = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    identity = {'pixel_id':'author-crop-sentinel2-point','sensor':'Sentinel-2 tutorial CSV',
        'processing_level':'unverified_author_tutorial_reflectance','bands':BANDS,'units':'reflectance_scaled_10000',
        'spatial_reference':{'type':'unreferenced_point','source_id':URL}}
    preparation = {'source_url':URL,'source_commit':REVISION,'source_sha256':hashlib.sha256(source_csv.read_bytes()).hexdigest(),
        'source_rows':len(records),'prepared_dates':len(dates),'duplicate_date_rows':len(records)-len(dates),
        'canonical_band_mapping':dict(zip(BANDS,('B2','B3','B4','B8','B11','B12'))),
        'qa_mapping':'QA60>0 -> cfmask4, QA60=0 ->0; no inferred cloud-shadow mask',
        'invalid_clear_reflectance_rows_to_fill255':invalid_clear,
        'same_day_preparation':'sort dates; median clear observations on duplicate days; otherwise first available flagged observation',
        'scope':'real author agricultural point, adapted standard6 profile; no GT and not exact flexible5+EVI tutorial replication'}
    for name, sel, filename in (('initialize',slice(None,split),'manifest.json'),('update',slice(split,None),'update_manifest.json')):
        series_path=output/f'{name}_series.npz'
        np.savez_compressed(series_path,dates=dates[sel],values=values[sel],qa=qa[sel])
        manifest={'schema_version':'0.1','identity':identity,'series_path':str(series_path),
            'policy_path':str(policy_path),'policy_sha256':policy_hash,
            'as_of':date.fromordinal(int(dates[sel][-1])).isoformat(),'source_preparation':preparation}
        (output/filename).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    wrong=json.loads((output/'update_manifest.json').read_text());wrong['identity']['pixel_id']='different-field';(output/'wrong_identity_manifest.json').write_text(json.dumps(wrong,indent=2),encoding='utf-8')
    (output/'replay_manifest.json').write_bytes((output/'manifest.json').read_bytes())
    (output/'source.json').write_text(json.dumps(preparation,indent=2),encoding='utf-8')
    return {'rows':len(dates),'init_rows':split,'new_rows':len(dates)-split,'clear_count':int((qa==0).sum())}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source_csv',type=Path);parser.add_argument('output_dir',type=Path)
    args=parser.parse_args();print(json.dumps(prepare(args.source_csv,args.output_dir)))
