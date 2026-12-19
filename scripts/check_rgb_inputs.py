"""Local Scene C integration. Reuse exact saved language decisions, run MCP calls live."""
import sys
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_framework.input_review import run_checked, quality_issue, GRID, QUALITY, PROFILE, REGISTER
from scripts.check_uniform_review import SavedChat
from scripts.run_paired18 import (ROOT, RUNS, REPORT, CAT, SERVICES, MCPBridge, read, save,
                                  bound, sha, stamp)
sys.path.append(str(ROOT/'mcp_services/scene_review/.venv/Lib/site-packages'))
import cv2
import numpy as np

OUT=ROOT/'reports/rgb-input-review'


def perturb(a,b,folder):
    folder.mkdir(exist_ok=True,parents=True)
    frame=cv2.imread(str(a))
    after=cv2.imread(str(b))
    assert frame.shape==after.shape==(256,256,3)
    matrix=np.array([[1.,0.,6.],[0.,1.,-4.]])
    def shift(x):
        return cv2.warpAffine(x,matrix,(256,256),borderMode=cv2.BORDER_REFLECT_101)
    variants={'normal':b,'same':a}
    for name,data in [('shift',shift(frame)),('shift_actual',shift(after)),
                      ('blur',cv2.GaussianBlur(after,(0,0),3)),('constant',np.full_like(after,127))]:
        dest=folder/(name+'.png')
        if not cv2.imwrite(str(dest),data):
            raise ValueError('Fixture write failed')
        variants[name]=str(dest)
    return variants


def jobs():
    return {k:v for k,v in read(REPORT/'cases.json')['jobs'].items()
            if v['truth'] and k[:3] in ('T01','T02','T03','T05')}


def main():
    folder=ROOT/'outputs/rgb-input-review'/uuid4().hex[:10]
    print(folder,flush=True)
    catalog=read(CAT)
    assert read(REPORT/'verified-protocol.json')['catalog']==stamp(catalog)
    audit=read(REPORT/'audit.json')['records']
    gpu=Lock()
    class Live(MCPBridge):
        def invoke(self,name,args):
            with (Lock() if self.tools[name]['server'] in ('domain_review','scene_review') else gpu):
                return super().invoke(name,args)
    def check(job):
        key,case,variant=job
        x=bound(case['args'])
        run=folder/(key+'-'+variant)
        if variant!='normal':
            x['after']=perturb(x['before'],x['after'],run/'fixtures')[variant]
            x['confirm_alignment']=False
        prior=RUNS/key/'agent'
        assert sha(prior/'trace.json')==audit[key+'/agent']
        chat=SavedChat(prior,audit)
        bridge=Live(SERVICES,run)
        bridge.tools=catalog['tools']
        trace=run_checked(bridge,chat,case['question'],review_uniform=True,**x)
        log=trace['input_review']
        row=dict(case=key,variant=variant,status=trace['status'],reason=trace['reason'],
                 stages=[r['tool'] for r in trace['stages']],record=run.relative_to(ROOT).as_posix(),
                 alignment=log.get('initial',{}).get('alignment',{}).get('status'),
                 flags=log.get('initial',{}).get('flags'),caller=log.get('relied_on_caller',False),
                 review=trace.get('review',{}).get('state'),decisions_reused=chat.index)
        if 'valid_mask' in log:
            valid=cv2.imread(log['valid_mask'],0)
            assert valid.shape==(256,256) and np.isin(valid,[0,1]).all()
            row['valid_pixels']=int(valid.sum())
        if trace['deliveries']:
            p=trace['deliveries'][0]['artifacts']['mask_label']
            ref=read(prior/'trace.json')['deliveries'][0]['artifacts']['mask_label']
            row['same_mask']=sha(p)==sha(ref)
        assert trace['calls']==len(bridge.invocations)<=10
        for call in bridge.invocations:
            for artifact in call.get('verified_artifacts',[]):
                assert sha(artifact['path'])==artifact['sha256']
        print(row,flush=True)
        save(run/'check.json',row)
        return row
    selected=[(k,v,'normal') for k,v in jobs().items() if k.endswith('a')]
    selected=[('T01a',jobs()['T01a'],v) for v in ('constant','shift','blur')]+selected
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(check,selected))
    save(folder/'checks.json',results)
    assert all(r.get('same_mask') for r in results if r['variant']=='normal')
    assert all('rs_select_change_tools' not in r['stages'] and r['status']=='needs_review'
               for r in results if r['variant']!='normal')
    save(OUT/'live.json',results)


if __name__=='__main__':
    main()
