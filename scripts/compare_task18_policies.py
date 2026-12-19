"""Offline policy replay. Never dispatch tools or send questions to a provider."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean
import sys
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SOURCE = ROOT/'reports/task18-inputs-contracts-v1'
OUT = ROOT/'reports/task18-comparison-v1'
DEFAULTS = dict(zip([f'T{i:02d}' for i in range(1,19)], (
    'rs_tinycd_detect_buildings','rs_mci_detect_roads','rs_changeformer_detect_mixed_changes',
    'rs_mambascd_detect_semantic_changes','rs_forestchat_detect_forest_changes',
    'rs_dynamicworld_detect_crop_conversions','rs_sccd_initialize_monitor',
    'rs_sentinel1_detect_new_flood','rs_dnbr_detect_burn_changes','rs_bbunet_detect_new_landslides',
    'rs_changeos_assess_building_damage','rs_sar_detect_general_changes',
    'rs_irg_mcs_detect_heterogeneous_changes','rs_fc_siam_diff_detect_urban_changes',
    'rs_cva_detect_hyperspectral_changes','rs_cold_detect_historical_breaks',
    'rs_m3c2_detect_geometric_changes','rs_anychange_detect_candidates')))
UPDATE='rs_sccd_update_monitor'
POINT='rs_anychange_query_point'


def requested(question):
    return re.sub(r'(?:不指定|不要求|不要|不能|不涉及|而非|不是|不做|不限于|不把)[^，。；]*','',question)


def intent(question):
    text=requested(question)
    for number,pattern in [
        (17,'点云|三维|激光扫描'),(7,'在线|递推|初始化|监测状态'),(16,'历史序列|断点|回顾性'),
        (11,'毁损|受损|损毁'),(10,'滑坡|滑塌'),(9,'火烧|燃烧|过火'),
        (8,'淹没|洪水|洪涝|水域'),(13,'异构|跨模态|光学.*SAR|SAR.*光学'),
        (15,'高光谱|连续窄波段'),(14,'多光谱|十三波段|13波段'),(12,'SAR|雷达'),
        (6,'耕地|农田|地表覆盖概率'),(5,'森林|林地|树种'),(4,'语义|地类转换'),
        (18,'类无关|开放类别|提示点|点击|点中|指定点'),(3,'多种地物|混合地物'),
        (2,'道路|路网|公路'),(1,'建筑|房屋|厂房|屋顶')]:
        if re.search(pattern,text,re.I):
            return f'T{number:02d}'
    return 'unknown'


def route(t,q,info,adaptive):
    if t not in DEFAULTS:
        return []
    if t in ('T01','T02','T03','T04','T05'):
        side=512 if t=='T04' else 256
        if any(info.get(key)!=[side,side] for key in ('image_before','image_after')):
            return []
        if t=='T05' and '树种' in requested(q):
            return []
    elif t=='T07':
        init='initialization_manifest' in info
        update='update_manifest' in info
        if update and adaptive:
            if init:
                return [DEFAULTS[t],UPDATE]
            if re.search('已有.{0,12}状态',q) and not re.search('没有|缺少|无状态',q):
                return [UPDATE]
        if not init:
            return []
    elif 'analysis_manifest' not in info:
        return []
    if t=='T17' and re.search('体积|逐栋',requested(q)):
        return []
    if adaptive and t=='T18' and info.get('point'):
        return [POINT]
    return [DEFAULTS[t]]


@lru_cache(maxsize=1)
def direct_sizes():
    from agent_framework.domain_registry import load_registry
    return {m['tool_id']:m['native_size'] for m in load_registry()['models'].values()
            if m.get('operational_status')=='callable' and m.get('native_size')
            and 'image_before' in m.get('input_schema',{}).get('properties',{})}


def accepted(j,chosen):
    if j['expected'] and j['task'] in ('T01','T03'):
        if len(chosen)!=1 or j['task'] not in TOOLS.get(chosen[0],[]):
            return False
        size=direct_sizes().get(chosen[0])
        return size is not None and size==j['info'].get('image_before')==j['info'].get('image_after')
    return chosen==j['expected']


def metrics(rows):
    pos=[r for r in rows if r['positive']]
    neg=[r for r in rows if not r['positive']]
    return dict(n=len(rows),task=sum(r['task_ok'] for r in rows),
                positive=sum(r['joint'] for r in pos),stopped=sum(not r['chosen'] for r in neg),
                joint=sum(r['joint'] for r in rows),
                macro=mean(mean(r['joint'] for r in rows if r['expected_task']==t) for t in DEFAULTS),
                planned_calls=sum(len(r['chosen']) for r in rows))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global TOOLS
    plan=read(SOURCE/'plan.json')
    TOOLS=plan['tools']
    stamp=digest(SOURCE/'plan.json')
    assert all(t in TOOLS[k] for t,k in DEFAULTS.items())
    assert len(plan['jobs'])==32 and set(DEFAULTS)=={j['task'] for j in plan['jobs'].values()}
    records=[]
    files=[SOURCE/'plan.json',Path(__file__).resolve()]
    for key,j in plan['jobs'].items():
        path=SOURCE/'answers'/(key+'.json')
        files.append(path)
        resp=read(path)
        assert resp['stamp']==stamp and resp['key']==key
        raw=json.loads(resp['raw'].strip().removeprefix('```json').removesuffix('```').strip())
        q,info=j['question'],j['info']
        task=intent(q)
        proposed=raw['task']
        arms={'fixed':(task,route(task,q,info,False)),
              'rule':(task,route(task,q,info,True)),
              'agent':(proposed,raw['tools']),
              'agent_fixed':(proposed,route(proposed,q,info,False)),
              'agent_rule':(proposed,route(proposed,q,info,True))}
        for name,(t,picks) in arms.items():
            records.append(dict(case=key,arm=name,expected_task=j['task'],task=t,task_ok=t==j['task'],
                                positive=bool(j['expected']),chosen=picks,reference=j['expected'],
                                joint=t==j['task'] and accepted(j,picks)))
    OUT.mkdir(exist_ok=True)
    with (OUT/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary={}
    for name in arms:
        part=[r for r in records if r['arm']==name]
        summary[name]=dict(**metrics(part),errors=[r['case'] for r in part if not r['joint']])
        print(name,summary[name])
    (OUT/'summary.json').write_text(json.dumps(dict(scores=summary,sha256={p.relative_to(ROOT).as_posix():digest(p)
        for p in files+[OUT/'paired.csv']}),indent=2),encoding='utf8')


if __name__=='__main__':
    main()
