"""Rank published automatic alerts. No access to evaluation truth or metrics in this step."""
from pathlib import Path
import sys,json,hashlib,bisect
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import D,HERE,OLD,data,write,stamp,sha,logcsv,counts,Counter,defaultdict
from PIL import Image
SERVED={"forest":"rs_forestchat_detect_forest_changes","road":"rs_mci_detect_roads","semantic":"rs_mambascd_detect_semantic_changes",
    "land256":"rs_bifa_sysu_detect_changes","land512":"rs_bifa_dsifn_detect_changes","crop":"rs_bifa_clcd_detect_changes"}
def binning(positive,total):
    assert 0<positive<=total
    return bisect.bisect_left([total,10*total,50*total,200*total],1000*positive)
def fit():
    old=counts(OLD)
    assert len(old)==593
    whole=Counter()
    groups=Counter()
    for d in old.values():
        t,f,n,u=d['masks']['table_bifa']
        if not t+f:continue
        method=SERVED[d['domain']]
        category=binning(t+f,t+f+n+u)
        empty=int(t+n==0)
        whole[method,0]+=1;whole[method,1]+=empty
        groups[method,category,0]+=1;groups[method,category,1]+=empty
    prior={}
    for method in SERVED.values():
        center=(whole[method,1]+1)/(whole[method,0]+2)
        prior[method]={}
        for b in range(5):
            size=groups[method,b,0]
            errors=groups[method,b,1]
            prior[method][b]=dict(support=size,empty=errors,risk=(errors+10*center)/(size+10))
    write('prior.json',prior)
    return prior,set(old)
def predictions():
    batch=data(stamp(D/'deepseek/dsfresh.json'))['batch']
    assert batch=='10d8b7ef4c4fa363'
    root=D/'panels'/batch
    task=data(root/'transport.json')['receipt']
    assert sha(root/'closed.json')==task['sha256'] and task['name']=='dsfresh'
    close=data(root/'closed.json')
    assert len(close['receipts'])==966
    for k,h in sorted(close['receipts'].items()):
        p=root/'records'/(k+'.json')
        assert sha(p)==h
        r=data(p)
        assert r['id']==k and len(r['live']['deliveries'])==1
        delivery=r['live']['deliveries'][0]
        image=Path(delivery['artifacts']['mask_label'])
        assert image.resolve().is_relative_to(root/'live'/k) and sha(image)==r['live']['artifacts'][str(image)]
        yield k,r['live']['status'],delivery['tool'],image
def run():
    prior,keys=fit()
    rows=[];candidates=[]
    for k,status,name,image in predictions():
        assert k not in keys and name in prior
        with Image.open(image)as im:
            assert im.width==im.height and im.width in (256,512) and im.mode in ('L','P')
            hist=im.histogram()
            total=im.width*im.height
            assert hist[0]+hist[1]==total
            pos=hist[1]
        row=dict(id=k,tool=name,status=status,area=pos,total=total,ratio=pos/total,risk="",tie=hashlib.sha256(('mac-review-priority-2026-12-24/'+k).encode()).hexdigest(),learned="",smallest="")
        rows.append(row)
        if status=='completed'and pos:
            row['risk']=prior[name][binning(pos,total)]['risk']
            candidates.append(row)
    for method,order in [('learned',lambda a:(-a['risk'],a['tie'])),('smallest',lambda a:(a['ratio'],a['tie']))]:
        for i,r in enumerate(sorted(candidates,key=order),1):r[method]=i
    assert len(rows)==966
    logcsv('ranks.csv',rows)
    write('ranking.json',dict(count=len(rows),candidates=len(candidates),prior=sha(HERE/'prior.json'),rank=sha(HERE/'ranks.csv'),
        checked_masks=len(rows),script=sha(Path(__file__)),training=sha(OLD/'counts.csv'),states=dict(Counter(r['status']for r in rows))))
    print('ranked',len(candidates),'of',len(rows),sha(HERE/'ranks.csv'))
if __name__=='__main__':run()
