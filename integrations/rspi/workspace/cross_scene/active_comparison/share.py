"""Produce a minimal, provider-free public-sample recount. Never ship the underlying reports or prompts."""
from pathlib import Path
import csv,sys,json,hashlib,shutil,zipfile
HERE=Path(__file__).resolve().parent
D=HERE.parent
sys.path.insert(0,str(HERE))
from summarize import cm,doc,dump,flag,sha,need,writecsv,add_tiny
from independent import run
OUTPUT=HERE/'numbers'
def one(phase):
    base=HERE/phase
    folder=OUTPUT/phase
    folder.mkdir(parents=True,exist_ok=True)
    details=doc(base/'details.json')
    roles={'agent':'assisted','rules':'rules','original':'base' if phase=='fresh'else 'separate_rules'}
    info=dict(changes=details['switches'],goals={},f1={},sensors=[])
    for a,b in roles.items():
        z=details['goals'][a]
        info['goals'][b]={k:z[k]for k in ('delivered','automatic','wrong','no_product','unique_coverage')}
        v=details['f1'][a]['support']
        score=v['checks'][0]if 'checks'in v else {}
        info['f1'][b]=dict(n=v['n'],source_agent=score.get('agent'),source_fixed=score.get('fixed'),lookup=score.get('table'),
                       best=score.get('best'),tiny=v.get('summary',{}).get('tiny',{}).get('macro'))
    mask=cm.parse(base);add_tiny(mask,phase)
    things=[];data=[];sensor=[]
    phrases={};pos={};parents={}
    for r in cm.read(base,'requests.csv'):
        k=r['id']
        i=pos.setdefault(k,int(r['mixed_index']))
        need(i==int(r['mixed_index']),'different order')
        t=phrases.setdefault((r['task'],r['question']),len(phrases)+1)
        things.append(dict(position=i,domain=r['domain'],arm=roles[r['arm']],phrase=t,target=r['task'],chosen=r['detected'],
                 complete_intent=int(flag(r['correct_goal'])),product=int(flag(r['has_product'])),status=r['status'],
                 binary=int(flag(r['binary_available'])),valid_candidates=int(r['eligible'])))
    for k,v in mask.items():
        unit=parents.setdefault((v['domain'],v['parent']),len(parents)+1)
        for arm,nums in v['masks'].items():
            if arm in cm.OTHER:continue
            data.append(dict(position=pos[k],domain=v['domain'],parent=unit,method=roles.get(arm,arm),**dict(zip(('tp','fp','fn','tn'),nums))))
    if phase=='mixed':
        for r in cm.read(base,'sensor.csv'):
            sensor.append(dict(position=pos[r['id']],domain=r['domain'],arm=roles[r['arm']],scored=int(flag(r['scored'])),
                                **{q:r[q]for q in ('tp','fp','fn','tn')}))
        info['sensors']=[dict(r,arm=roles[r['arm']])for r in details['sensor']]
        writecsv(folder/'sensors.csv',sensor)
    writecsv(folder/'dispatch.csv',things)
    writecsv(folder/'binary.csv',data)
    dump(folder/'summary.json',info)
def export():
    one('fresh');one('mixed')
    shutil.copyfile(HERE/'independent.py',OUTPUT/'independent.py')
    shutil.copyfile(HERE/'说明_复算.md',OUTPUT/'README.md')
    items=['independent.py','README.md','mixed/sensors.csv']+[f'{d}/{n}'for d in ('fresh','mixed')for n in ('dispatch.csv','binary.csv','summary.json')]
    for name in items:
        b=(OUTPUT/name).read_bytes()
        need(all(fragment not in b for fragment in (b'/Users/',b'api_key',b'Bearer ',b'raw_response',b'question=',b'OPENAI_',b'DEEPSEEK_')),'local-only field')
    dump(OUTPUT/'SHA256.json',{name:sha(OUTPUT/name)for name in items})
    run(OUTPUT)
    pack=HERE/'两轮工作台结果复算.zip'
    with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED)as z:
        for name in [*items,'SHA256.json']:z.write(OUTPUT/name,arcname=name)
    with zipfile.ZipFile(pack)as z:need(z.testzip()is None and len(z.namelist())==10,'pack error')
    print('package SHA-256',sha(pack))
if __name__=='__main__':export()
