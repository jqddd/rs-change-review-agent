"""Recount planning calls and output agreement from the two anonymized Mac runs. Python 3.9+."""
import csv,hashlib,json
from pathlib import Path

def check(ok, label):
    if not ok:
        raise ValueError(label)

def recount(data):
    used=set()
    sums={v:0 for v in ('old','first','history','defer','prev_delivery','new_delivery','same_op','same_tool','same_state',
                       'reason_text_diff','mask_pairs','same_masks','map_pairs','same_maps')}
    for i,r in enumerate(data,1):
        check(i==r['position'] and 1<=r['profile']<=i,'request order')
        first=r['profile'] not in used
        check((r['profile']==i)==first and r['first']==int(first),'first occurrence')
        used.add(r['profile'])
        check(r['old']>=1 and r['history']+r['defer']==r['old']-1,'secondary choices')
        check(all(n>=0 for n in r.values()),'negative number')
        check(all(r[a]<=1 for a in ('first','prev_delivery','new_delivery','same_op','same_tool','same_state',
                                      'reason_text_diff','mask_pairs','same_masks')),'binary field')
        check(r['same_masks']<=r['mask_pairs']<=r['map_pairs'] and r['same_maps']<=r['map_pairs'],'output coverage')
        for name in sums:sums[name]+=r[name]
    before=sums['old']
    check(before==len(data)+sums['history']+sums['defer'],'planning count')
    # Only report the counterfactual once every two-candidate case has a confirmed local decision.
    check(not sums['defer'],'do not estimate online savings with deferral')
    return dict(sums,n=len(data),repeat=len(data)-len(used),
                cold_reduction=f"{1-len(used)/before:.2%}",no_repeats=f"{sums['history']/before:.2%}")

def run(folder):
    integrity=json.loads((folder/'SHA256.json').read_text(encoding='utf-8'))
    check(set(integrity)=={'fresh.csv','mixed.csv','README.md','recount_cost.py','totals.json'},'manifest')
    for k,v in integrity.items():
        check(hashlib.sha256((folder/k).read_bytes()).hexdigest()==v,k)
    out={}
    for tag in ('fresh','mixed'):
        with (folder/(tag+'.csv')).open(encoding='utf-8-sig',newline='')as stream:
            rows=[{k:int(v)for k,v in r.items()}for r in csv.DictReader(stream)]
        out[tag]=recount(rows)
        if tag=='fresh':
            for pos,title in [(603,'forest'),(515,'general')]:
                origin=rows[pos-1]['profile']
                sub=[{**r,'position':j,'profile':1} for j,r in enumerate((r for r in rows if r['profile']==origin),1)]
                out[title]=recount(sub)
    check(out==json.loads((folder/'totals.json').read_text(encoding='utf-8')),'different totals')
    for name,s in out.items():
        print(name,s['n'],'questions, from',s['old'],'replies to',s['first'],'estimated calls, saving',s['cold_reduction'],
              'equal masks',str(s['same_masks'])+'/'+str(s['mask_pairs']),'equal raster files',str(s['same_maps'])+'/'+str(s['map_pairs']))
    return out

if __name__=='__main__':run(Path(__file__).resolve().parent)
