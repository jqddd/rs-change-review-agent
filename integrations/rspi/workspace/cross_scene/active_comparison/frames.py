"""Independent local input check at full pixel precision. No re-encoding, image outputs or requests."""
from pathlib import Path
from collections import Counter
import json,hashlib,sys
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent
D=HERE.parent
P=D/'protocol'
def need(ok,s):
    if not ok:raise ValueError(s)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()
def audit(tag):
    cfg=read(P/(tag+'.job.json'));d={}
    for name,h in [('answers','evidence_key'),('entries','entries')]:
        path=P/(tag+'.'+name+'.json')
        need(sha(path)==cfg[h],'input manifest changed')
        d[name]=read(path)
    ids=set();phrases=set();parents=set();raw=set();exact=set();symmetric=set();files=0
    domains=Counter()
    for key in cfg['order']:
        entry=d['entries'][key];reply=d['answers'][key]
        if set(entry['inputs'])!={'before','after'}:continue
        ids.add(key);phrases.add(entry['question'])
        domain=reply['domain']
        domains[domain]+=1
        parents.add((domain,reply['parent']))
        for role in ('before','after'):
            p=Path(entry['inputs'][role])
            fp=sha(p)
            need(fp==entry['pins'][str(p)] and p.resolve().is_relative_to(D),'unverified picture')
            raw.add(fp)
            with Image.open(p)as im:
                need(im.mode=='RGB','unexpected input channels')
                a=np.asarray(im)
            need(a.shape==(reply['size'],reply['size'],3) and a.dtype==np.uint8,'shape changed')
            exact.add(digest(a))
            symmetric.add(min(digest(np.rot90(y,k))for y in (a,a[:,::-1]) for k in range(4)))
            files+=1
    summary=dict(pairs=len(ids),frames=files,unique_files=len(raw),unique_rgb=len(exact),unique_orientation_independent=len(symmetric),
                 phrases=len(phrases),source_parent_ids=len(parents),by_domain=domains,entries=cfg['entries'])
    return summary,dict(ids=ids,phrases=phrases,raw=raw,exact=exact,up_to_rotation_or_flip=symmetric)
def main():
    a,x=audit('dsmix');b,y=audit('dsfresh')
    need(a['pairs']==593 and b['pairs']==966,'wrong panel')
    result=dict(mixed=a,fresh=b,intersection={k:len(x[k]&y[k])for k in x})
    (HERE/'frames.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(a);print(b);print(result['intersection'])
if __name__=='__main__':main()
