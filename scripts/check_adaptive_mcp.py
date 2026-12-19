"""Local MCP integration checks with explicit tasks. No API key or LLM."""
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from agent_framework.mcp_bridge import MCPBridge,load_services
from agent_framework.adaptive import run_adaptive
from agent_framework.routing_evaluation import expanded_cases
from agent_framework.multimodal_evaluation import manifest_cases
from concurrent.futures import ThreadPoolExecutor
from threading import Lock


def main():
    folder=ROOT/'outputs'/'adaptive-check'/uuid4().hex[:12]
    print(folder,flush=True)
    samples=ROOT/'RS-Dataset/mcp-smoke'
    cases=[
        ('T07','chain','standard','sccd_monitor',dict(manifest=samples/'t07/manifest.json',
                                                      update=samples/'t07/update_manifest.json')),
        ('T17','detect','significance','m3c2,multidomain',dict(manifest=samples/'t17/analysis_manifest.json')),
        ('T14','detect','standard','fc_siam_diff,multidomain',dict(manifest=samples/'t14/analysis_manifest.json')),
        ('T18','point','standard','anychange',dict(manifest=samples/'t18/point_manifest.json')),
        ('T02','detect','standard','mci_road',dict(before=ROOT/'Multi_change/demo_images/A.png',
                                               after=ROOT/'Multi_change/demo_images/B.png',confirm_alignment=True))]
    a=ROOT/'Multi_change/demo_images/A.png'
    available={r['id']:r['inputs'] for r in expanded_cases(ROOT,a,a.with_name('B.png'))+
               manifest_cases(ROOT,a,a.with_name('B.png'))}
    for task,key,service,requirement in [
        ('T01','building','tinycd','standard'),('T03','mixed_binary','changeformer_dsifn','standard'),
        ('T04','semantic','mambascd_second','standard'),('T05','forest','forest_change','standard'),
        ('T06','crop_conversion','dynamicworld_transition','crop_transition'),
        ('T08','sar_flood','sar_flood','new_flood'),('T09','burn_spectral','burn_change','dnbr'),
        ('T10','landslide','bbunet','standard'),('T11','building_damage','changeos','standard'),
        ('T12','sar_general','sar_change','standard'),('T13','heterogeneous','irg_mcs','standard'),
        ('T15','hyperspectral','hyperspectral_cva','cva'),('T16','historical_breaks','cold_monitor','standard')]:
        x=available[key]
        kwargs=(dict(manifest=x['analysis_manifest']) if 'analysis_manifest' in x else
                dict(before=x['image_before'],after=x['image_after'],confirm_alignment=True))
        cases.append((task,'detect',requirement,service,kwargs))
    selected=[c for c in cases if not sys.argv[1:] or c[0] in sys.argv[1:]]
    if not selected:
        raise ValueError('No cases selected')
    gpu=Lock()
    def check(case):
        task,op,req,servers,kwargs=case
        bridge=MCPBridge(load_services(ROOT/'configs/agent/services.json','domain_review,'+servers),folder/task)
        bridge.discover()
        with (Lock() if task in ('T06','T07','T08','T09','T12','T13','T15','T16','T17') else gpu):
            result=run_adaptive(bridge,None,'local integration',intent=dict(task=task,operation=op,requirement=req),
                                **kwargs)
        print(task,result['status'],result['reason'],result['calls'],flush=True)
        return result['status']=='completed'
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes=list(pool.map(check,selected))
    return int(not all(outcomes))


if __name__=='__main__':
    raise SystemExit(main())
