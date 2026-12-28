"""Recount both candidates from their original fixed-model PNGs, bypassing the tabulated scores."""
from pathlib import Path
import sys,csv,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experience import OUT,D,doc,sha,history_pool,A,B,need
from PIL import Image
import numpy as np
def check(p,h):
    need(p.resolve().is_relative_to(D) and sha(p)==h,'changed fixed evidence')
    return p
def mask(p,h):
    with Image.open(check(p,h))as im:x=np.asarray(im)
    need(x.shape==(256,256) and np.isin(x,(0,1)).all(),'not a registered binary mask')
    return x
def verify():
    _,pool,_=history_pool()
    rows=[]
    for holdout,(tag,ctrl) in enumerate((('dsmix','control'),('dsfresh','nextcontrol'))):
        ref=doc(D/'logs'/('web-'+ctrl+'.json'))
        r=D/'panels'/ref['batch']
        need(ref['method']=='RSPi WebSocket' and ref['task']==doc(r/'report/published.json')['task'],'wrong source')
        c=doc(check(r/'closed.json',doc(r/'transport.json')['receipt']['sha256']))
        need(c['fixed'] and c['mode']=='rules','missing original control')
        q=doc(D/'protocol'/(tag+'.answers.json'))
        ids=[k for k in doc(D/'protocol'/(tag+'.job.json'))['order']if q[k]['domain']=='land256']
        for i,k in enumerate(ids,1):
            src=doc(check(r/'records'/(k+'.json'),c['receipts'][k]))['controls']
            gold=mask(Path(q[k]['target']),q[k]['target_sha256'])
            item=dict(group='fresh' if holdout else 'history',number=i)
            for j,(name,tool) in enumerate((('bifa',A),('cf',B))):
                rec=src[tool];need(rec['tool']==tool and rec['ok'],'ineligible tool')
                f=r/'fixed'/tool/k
                inv=doc(check(f/'invocations.json',rec['receipt']))
                need(len(inv)==1 and inv[0]['tool']==tool and inv[0]['ok'],'unexpected fixed invocation')
                h={a['path']:a['sha256'] for a in inv[0]['verified_artifacts']}
                file=rec['outputs']['mask_label']
                need(Path(file).resolve().is_relative_to(f),'unexpected mask')
                pred=mask(Path(file),h[file])
                tn,fp,fn,tp=map(int,np.bincount(2*gold.ravel()+pred.ravel(),minlength=4))
                need(pool[holdout][i-1][j]==(tp,fp,fn,tn),'integer mismatch')
                for col,value in zip(('tp','fp','fn','tn'),(tp,fp,fn,tn)):item[name+'_'+col]=value
            rows.append(item)
    with (OUT/'experience_input.csv').open('w',encoding='utf-8-sig',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    print('reverified',len(rows),'pairs',len(rows)*2,'candidate masks')
if __name__=='__main__':verify()
