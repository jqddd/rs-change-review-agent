"""Build reproducible numerical exhibits from the sealed runs. No private records in output."""
import csv,sys,json,zipfile,hashlib,io,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
D=H.parent
C=H/'cost_numbers'
sys.path.insert(0,str(H))
sys.path.insert(0,str(C))
from reuse_detail import csvfile,rows,must,truth,obj,digest
from recount_cost import run,recount

def save(name,value):
    (C/name).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
def phase(tag,complete):
    a=H/tag
    item=obj(a/'reuse.json');s=item['count']
    after=D/'reuse/runs'/s['batch']
    before=D/'panels'/s['source']
    assert_file=after/'report/selection.csv'
    must(s==obj(after/'report/evidence.json') and item['sha']==digest(assert_file) and item['planning_sha256']==digest(a/'planning.csv'),'source changed')
    must(not s['added_api'] and not s['m3'] and s['n']==s['detector_calls'],'rerun scope')
    prior=rows(before/'report/selection.csv')
    changes={i:0 for i in range(1,s['n']+1)}
    for r in item['difference']:changes[r['position']]+=1
    export=[]
    for i,(z,v,old) in enumerate(zip(rows(assert_file),rows(a/'planning.csv'),prior),1):
        k=z['id']
        must(k==old['id'] and i==int(z['index'])==int(v['position']) and int(z['first_position'])==int(v['profile']),'row pairing')
        data=[obj(base/'decisions'/(k+'.json')) for base in (before,after)]
        intents=[{k:v for k,v in r['intent'].items() if k!='reason'}for r in data]
        same_tool=[d['tool']for d in data[0]['deliveries']]==[d['tool']for d in data[1]['deliveries']]
        same_state=data[0]['status']==data[1]['status']
        must(same_state==truth(z['same_state']) and same_tool==truth(z['same_tool']),'decision mismatch')
        must(truth(z['correct_delivery'])==int(v['rerun_valid']) and truth(old['correct_delivery'])==int(v['prior_valid']),'delivery mismatch')
        ids=dict(position=i,profile=int(v['profile']),old=int(v['earlier_calls']),first=int(v['first']),history=int(v['history']),defer=int(v['deferred']))
        ids.update(prev_delivery=int(v['prior_valid']),new_delivery=int(v['rerun_valid']),same_op=int(intents[0]==intents[1]),
                   same_tool=int(same_tool),same_state=int(same_state),
                   reason_text_diff=int(data[0]['intent'].get('reason')!=data[1]['intent'].get('reason')),
                   mask_pairs=int(truth(z['comparable'])),same_masks=int(truth(z['identical'])),
                   map_pairs=int(v['maps']),same_maps=int(v['maps'])-changes[i])
        export.append(ids)
    tally=recount(export)
    expect=dict(n=s['n'],old=s['observed_original_calls'],first=s['first'],history=s['history'],repeat=s['repeat'],
         prev_delivery=item['old_valid'],new_delivery=s['correct_delivery'],same_tool=s['same_tool'],same_state=s['same_state'],
         mask_pairs=s['comparable'],same_masks=s['identical'],same_maps=sum(item['content_equal'].values()),map_pairs=sum(item['artifacts'].values()))
    must(all(tally[k]==v for k,v in expect.items()),'independent totals')
    print(tag,'decision field changes',tally['n']-tally['same_op'],'explanation changes',tally['reason_text_diff'],'no repeats',tally['no_repeats'])
    out={tag:tally}
    if tag=='fresh':
        for title,record in zip(('forest','general'),item['case_groups']):
            p=record['first']
            subset=[{**v,'position':i,'profile':1} for i,v in enumerate((v for v in export if v['profile']==p),1)]
            t=recount(subset)
            must(t['n']==record['requests'] and t['old']==record['n'] and t['same_masks']==record['identical'] and t['first']==1,'example total')
            out[title]=t
        must(len(out)==3,'examples')
    if complete:csvfile(C/(tag+'.csv'),export)
    return out
def build():
    dst=H/'规划请求复算.zip'
    totals={**phase('fresh',True),**phase('mixed',True)}
    save('totals.json',totals)
    names=['fresh.csv','mixed.csv','recount_cost.py','README.md','totals.json']
    save('SHA256.json',{n:digest(C/n) for n in names})
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED)as arc:
        for name in names+['SHA256.json']:
            b=(C/name).read_bytes()
            must(not any(v in b for v in (b'/Users/',b'Bearer ',b'/private/',b'api_key',b'127.0.0.',b'DEEPSEEK_',b'file://')),'unexpected text')
            arc.writestr(zipfile.ZipInfo(name),b,compress_type=zipfile.ZIP_DEFLATED)
    with tempfile.TemporaryDirectory(dir=H) as t,zipfile.ZipFile(buf)as z:
        must(z.testzip() is None,'archive')
        z.extractall(t)
        must(run(Path(t))==totals,'archive totals')
    if dst.is_file():must(dst.read_bytes()==buf.getvalue(),'existing package changed')
    else:dst.write_bytes(buf.getvalue())
    print('archive',dst.stat().st_size,digest(dst)[:16])
if __name__=='__main__':
    if sys.argv[1:]==['--fresh']:phase('fresh',False)
    elif len(sys.argv)==1:build()
    else:raise SystemExit('expected no arguments or --fresh')
