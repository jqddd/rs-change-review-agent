"""Independent, post-run audit of real local reuse, including ancillary maps. No model imports."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,sys
H=Path(__file__).resolve().parent
D=H.parent
R=D/'reuse'
CASE_POSITIONS=(603,515)
LABELS={'fresh':'五类新图','mixed':'九类混排'}
def must(x,msg):
    if not x:raise ValueError(msg)
def obj(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def csvfile(p,data):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def truth(s):
    must(s in ('True','False'),'bad flag')
    return s=='True'
def raster_same(a,b):
    import numpy as np
    if a.suffix.lower()=='.png':
        from PIL import Image
        with Image.open(a) as x,Image.open(b)as y:
            return x.mode==y.mode and np.array_equal(np.asarray(x),np.asarray(y))
    if a.suffix.lower()in ('.tif','.tiff'):
        import rasterio
        with rasterio.open(a)as x,rasterio.open(b)as y:
            if not (x.crs==y.crs and x.transform==y.transform and x.shape==y.shape and x.dtypes==y.dtypes and str(x.nodatavals)==str(y.nodatavals)):return False
            return np.array_equal(x.read(),y.read(),equal_nan=True)and np.array_equal(x.read_masks(),y.read_masks())
    raise ValueError('unknown data file')
def data_maps(base,case):
    k=case['id']
    fd=base/'decisions'/(k+'.json')
    sealed=obj(fd)
    folder=base/'live'/k
    out={}
    for run in sealed['deliveries']:
        for name,val in run['artifacts'].items():
            if name=='run_record':continue
            p=Path(val)
            must(p.resolve()==p and p.is_relative_to(folder)and p.suffix.lower() in ('.png','.tif','.tiff'),'output path')
            h=digest(p)
            must(h==sealed['artifacts'][val]and name not in out,'different map')
            out[name]=(h,p)
    return out
def collect(phase):
    mode='reuse-'+phase;spec=obj(R/'release.json')['jobs'][mode]
    event=obj(R/'evidence'/('receipt-'+mode+'.json'))
    base=R/'runs'/event['batch']
    parent=D/'panels'/spec['original_batch']
    origin=obj(D/'logs'/('web-'+spec['source']+'.json'))
    must(event['project']==origin['project'] and spec['original_batch']==origin['batch'],'wrong reference batch')
    for root,task in ((base,event),(parent,origin)):
        audit=obj(root/'report/published.json')
        pub=obj(root/'report/publication.json')
        must(task['task']==audit['task'] and audit['batch']==task['batch']==pub['batch'] and digest(Path(task['report']))==audit['reportHash'],'not a validated project receipt')
        for name,v in pub['digests'].items():must(digest(root/'report'/name)==v,'report changed')
    s=obj(base/'report/evidence.json')
    data=rows(base/'report/selection.csv')
    prior=rows(parent/'report/selection.csv')
    first=obj(R/(mode+'.first.json'))
    must(len(data)==s['n']==len(prior)==spec['count'],'missing items')
    must(s['added_api']==0 and s['source']==spec['original_batch'] and s['registration']==digest(R/'release.json'),'different source')
    info=obj(parent/'report/audit.json')['usage']
    labels=obj(D/'protocol'/(spec['source']+'.answers.json'))
    linked=defaultdict(list);outputs=Counter();same=Counter();identical=Counter()
    cases=[];differences=[];groups={};table=[]
    for i,(r,p)in enumerate(zip(data,prior),1):
        k=p['id']
        must(k==r['id'] and i==int(p['order'])==int(r['index']),'unpaired or wrong order')
        key=r['prompt']
        pos=groups.setdefault(key,i)
        must(r['method']==('first' if pos==i else 'repeat') and pos==int(r['first_position'])==first[key]['position'],'repeat key')
        history=r['secondary'].split(',') if r['secondary'] else []
        must(set(history)<={'history','defer'},'unlicensed retry')
        old=obj(parent/'live'/k/'prompt-evidence.json')
        must(len(old)>=1 and old[0]['effective']==first[key]['effective'],'message mismatch')
        if pos==i:must(old[0]['response']==first[key]['response'],'first response')
        before=data_maps(parent,r);after=data_maps(base,r)
        observed=set(before)|set(after)
        good=True
        for name in sorted(observed):
            outputs[name]+=1
            eq=name in before and name in after
            byte_eq=eq and before[name][0]==after[name][0]
            if byte_eq:identical[name]+=1
            eq=byte_eq or eq and raster_same(before[name][1],after[name][1])
            if eq:same[name]+=1
            else:
                good=False
                differences.append(dict(position=i,artifact=name,original=name in before,rerun=name in after))
        for field in ('same_state','same_tool','correct_delivery','has_mask','prior_mask','identical'):truth(r[field])
        must(truth(r['has_mask'])==('mask_label'in after) and truth(r['prior_mask'])==('mask_label'in before),'mask availability')
        matched=truth(r['exact_goal'])and truth(r['same_state'])and truth(r['same_tool'])
        linked[key].append(dict(id=k,order=i,tool=r['tool'],n=len(old),same=matched,paired=truth(r['comparable']),
                    identical=truth(r['identical']),maps_equal=bool(observed)and good,history=history.count('history'),defer=history.count('defer'),
                    delivered=truth(r['correct_delivery']),previous=truth(p['correct_delivery']),task=labels[k]['task']))
        table.append(dict(phase=phase,position=i,profile=pos,earlier_calls=len(old),first=1 if pos==i else 0,history=history.count('history'),
                    deferred=history.count('defer'),same_intent_tool_state=int(matched),maps=len(observed),same_maps=int(bool(observed)and good),
                    prior_valid=int(truth(p['correct_delivery'])),rerun_valid=int(truth(r['correct_delivery']))))
    def summarize(items):
        v=Counter()
        for item in items:v.update({k:item[k]for k in ('n','same','paired','identical','maps_equal','history','defer','delivered','previous')})
        return dict(requests=len(items),**v)
    z=summarize([item for group in linked.values()for item in group])
    must(z['n']==spec['original_calls']==s['observed_original_calls']==info['api'],'source count')
    for a,b in [('paired','comparable'),('identical','identical'),('delivered','correct_delivery'),('history','history'),('defer','defer')]:
        must(z[a]==s[b],'different validation tally')
    must(len(linked)==s['first']==len(first) and len(data)-len(first)==s['repeat'],'profiles')
    must(same['mask_label']==s['identical'],'mask audit failed')
    if phase=='fresh':
        for position in CASE_POSITIONS:
            k=next(x['id'] for group in linked.values() for x in group if x['order']==position)
            which=next(g for g in linked.values() if any(a['id']==k for a in g))
            cases.append(dict(example=k,position=next(a['order']for a in which if a['id']==k),first=which[0]['order'],
                     tasks=dict(Counter(g['task']for g in which)),tools=dict(Counter(g['tool']for g in which)),**summarize(which)))
    return dict(job=mode,batch=s['batch'],reference=s['source'],profiles=len(linked),singleton=sum(len(v)==1 for v in linked.values()),
             count=s,old_valid=z['previous'],both_same=z['same'],map_pairs=z['maps_equal'],artifacts=dict(outputs),content_equal=dict(same),
             byte_equal=dict(identical),difference=differences,case_groups=cases,sha=digest(base/'report/selection.csv')),table
def main(phase):
    result,table=collect(phase)
    target=H/phase
    target.mkdir(exist_ok=True)
    csvfile(target/'planning.csv',table)
    result['planning_sha256']=digest(target/'planning.csv')
    (target/'reuse.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,sort_keys=True)+'\n')
    s=result['count']
    print(phase,s['n'],'original',s['observed_original_calls'],'first',s['first'],'comparable',s['comparable'],'same',s['identical'],
          'artifacts',sum(result['artifacts'].values()),'changed',len(result['difference']))
if __name__=='__main__':
    must(sys.argv[1]in LABELS,'job')
    main(sys.argv[1])
