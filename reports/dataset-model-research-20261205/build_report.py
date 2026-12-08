"""Render the phase-two research artifact using only Python's standard library."""
import csv
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'research.json'
d = json.loads(DATA.read_text(encoding='utf-8'))
d.update({
    'schema_version': '1.0',
    'scope': '对原清单第二阶段2.1–2.5进行首轮联合调研。已给出资源与候选结论，明确保留未核实项；不是所有资源已可运行，也不是全量论文/许可审计或精度验收。',
    'source_checklist': 'D:/遥感agent/多数据集算法联合调研任务清单.html',
    'boundaries': ['不训练、不微调、不改网络', '没有新增数据集/权重下载或模型推理', '不修改原清单的勾选状态', '不修改现有MCP服务或Agent路由', '论文/发布者指标与本机实测分开'],
})
tasks = {
    'T01': ('RGB建筑变化', '建筑变化二值Mask'),
    'T02': ('道路变化', '道路变化Mask'),
    'T03': ('通用光学变化', '混合地物变化Mask'),
    'T04': ('语义变化', '变化区域及两期地类/转换'),
    'T05': ('森林变化', '定义明确的森林/树覆盖变化候选'),
    'T06': ('土地覆盖/耕地转移', '地类转移及持续性证据'),
    'T07': ('农业时序监测', '点历史状态/异常/断点，非现成作物类别'),
    'T08': ('洪水', '水域/新增淹水候选，依输入和证据区分'),
    'T09': ('火烧', '指数或烧痕候选；烈度需额外协议'),
    'T10': ('滑坡', '滑坡分割或新增滑坡候选，分开定义'),
    'T11': ('建筑毁损', '定位与毁损等级，非普通建筑变化'),
    'T12': ('同模态SAR变化', 'SAR变化候选'),
    'T13': ('异构影像变化', '异构变化差异/Mask'),
    'T14': ('多光谱变化', '城市变化或语义转换，按具体数据定义'),
    'T15': ('高光谱变化', '谱变化得分/二值候选'),
    'T16': ('长时序变化', '分段轨迹/断点/变化幅度'),
    'T17': ('三维变化', '几何距离/显著性或学习型变化类别'),
    'T18': ('零样本/点查询', '类别无关变化候选区域'),
}
status = {r['status']: r['status_label'] for r in d['records']}
d['status_definitions'] = status
d['status_warning'] = '“官方任务权重入口已核实”只表示作者文档/发布目录能对应到该任务的权重入口，可能只是文件夹。它不等于清单阶段三A档“官方完整权重＋明确训练来源＋可推理”；网盘存活、精确文件、加载兼容、完整许可和独立场景精度仍需后续核验。'

source = {s['id']: s for s in d['sources']}
local = [
    ('local-six', 'reports/six-model-suitability-20261123/model_sources.json', '已有六建筑模型来源与SNUNet-C16精确文件记录；不是本轮新实验'),
    ('local-fcs', 'algorithms/fc_siam_diff/checkpoint.json', '已有第三方OSCD13波段权重来源、通道与SHA'),
    ('local-bb', 'algorithms/bbunet/checkpoint.json', '已有BBUnet实际任务checkpoint hparams与来源'),
    ('local-os', 'algorithms/changeos/checkpoint.json', '已有ChangeOS任务权重来源与SHA'),
]
project = ROOT.parent.parent
for sid, p, note in local:
    f = project / p
    d['sources'].append({'id': sid, 'url': f.as_posix(), 'checked_at': '2026-12-05', 'verification': '已读取既有本机记录；本轮未重新加载模型', 'note': note, 'local_file_sha256': hashlib.sha256(f.read_bytes()).hexdigest()})
source = {s['id']: s for s in d['sources']}
datasets = {x['id']: x for x in d['datasets']}
ddpm_entries = {x['variant']: x['url'] for x in json.loads((ROOT/'ddpm-weight-entries.json').read_text(encoding='utf-8'))['entries']}
for r in d['records']:
    if r['algorithm'].startswith('DDPM-CD'):
        r['checkpoint']['url'] = ddpm_entries[r['dataset_id']+'-'+r['algorithm'].split('t=')[1]]
    r['dataset_name'] = datasets[r['dataset_id']]['name']
    r['evaluation_status'] = '仅提取作者报告值，未本机复测' if r.get('publisher_reported_metrics') else '未逐checkpoint核准评估数值/划分；空数组不表示作者从未评估'
    if r.get('publisher_reported_metrics'):
        r['evaluated_on'] = [{'dataset_id': r['dataset_id'], 'evidence_type': 'publisher_reported', 'metrics': r['publisher_reported_metrics']}]
    r['input'] = r.get('input', datasets[r['dataset_id']]['input_contract'])
    r['output_contract'] = '；'.join(dict.fromkeys(tasks[t][1] for t in r['task_ids']))
    r['runtime_verified_this_round'] = False
    r['integration_state'] = r['local_status']
    if r.get('local_evidence'):
        sid = 'local-fcs' if 'fc_siam_diff' in r['local_evidence'] else 'local-bb' if 'bbunet' in r['local_evidence'] else 'local-os' if 'changeos' in r['local_evidence'] else 'local-six'
        r['source_ids'].append(sid)
    r['source_ids'] = list(dict.fromkeys(r['source_ids']))
    r['evidence_urls'] = [source[x]['url'] for x in r['source_ids']]
    r['readiness_grade_A_confirmed'] = False

coverage_rows = [
    ('2.1','LEVIR-CD算法/权重','首轮已核','TinyCD、BIT、ChangeFormer、DDPM、BiFA；SNUNet-C16为既有Open-CD复现来源；FC-Siam RGB专用权重待确认。'),
    ('2.1','WHU-CD算法/权重','首轮已核','TinyCD whu_best、DDPM-WHU、BiFA-WHU、MambaBCD-WHU；原场景/裁片与空间划分待冻结。'),
    ('2.1','S2Looking侧视','首轮已核','ChangerEx-R18有配置、权重入口和作者测试值；BAN未核准精确任务文件。'),
    ('2.1','SYSU/CDD/DSIFN','首轮已核','DSIFN有ChangeFormer/DDPM/BiFA；SYSU有BiFA/Mamba；CDD有SNUNet/DDPM；标签范围不可混用。'),
    ('2.1','补充强基线','首轮已核','新增BiFA、MambaBCD、ChangerEx/BAN资源；未按不同论文分数做总排名。'),
    ('2.1','二值标签语义','规则草案','建筑、混合变化、耕地与季节外观分开；同为二值不表示同任务。'),
    ('2.2','LEVIR-MCI','首轮已核','MCI三类与Caption；道路专项效果和第二个道路任务权重仍缺。'),
    ('2.2','SECOND/HRSCD/Hi-UCD','部分确认','SECOND Tiny/Base文件已核；HRSCD/Hi-UCD专项完整权重未确认。'),
    ('2.2','QFabric','部分确认','已读原论文和当前发布卡；原代码链接失败，来源关联、影像授权、完整权重与转换待核。'),
    ('2.2','类别映射','规则草案','保存源类别/忽略类/不可细分项；HRSCD人工地表不能拆道路建筑；SECOND未变化区无完整地类。'),
    ('2.3','Forest-Change','首轮已核','Forest-Change与LEVIR-MCI-Trees有任务入口；JL1目标域权重待确认，Trees原Mask需审。'),
    ('2.3','HRSCD/CLCD/GFC','首轮已核','CLCD是耕地变化；GFC是年度派生产品；不能都当森林人工GT。'),
    ('2.3','产品/时序算法','首轮已核','DW产品与SavedModel、COLD/S-CCD/CCDC/LandTrendr区分；当前工具实现范围另列。'),
    ('2.3','森林事件定义','规则草案','损失/增益/火灾/采伐与一般地类变化分开；无原因证据不得自动赋因。'),
    ('2.4','洪水','部分确认','Kuro、WorldFloods、Prithvi有入口；Prithvi洪水用S2，UrbanSARFloods完整权重未确认。'),
    ('2.4','火烧','部分确认','MTBS/FireCCI/Burn2Scar与指数法；HLS-Prithvi完整文件；Burn2Scar专用权重未确认。'),
    ('2.4','滑坡','首轮已核','BBUnet双期与L4S单期U-Net均有入口；输出目标不同。'),
    ('2.4','建筑毁损','首轮已核','ChangeOS-xBD、ChangeMamba-BRIGHT和DamageFormer跨事件；Bi-SRNet不等于毁损模型。'),
    ('2.4','灾种/实例/等级','规则草案','事件留出；定位与等级分开；2026实例扩展与原栅格任务分别处理。'),
    ('2.5','SAR','部分确认','Gao版Ottawa/Yellow River资源已查；单位和专用深度任务权重有缺口，经典法不需神经权重。'),
    ('2.5','异构','部分确认','Italy内置、California归一化已核；Shuguang仅demo分支；Gloucester原包待绑定。'),
    ('2.5','多光谱','部分确认','OSCD13波段与第三方FC-Siam已核；Landsat-SCD发布页失败，通道/任务权重待核。'),
    ('2.5','高光谱','部分确认','四数据集作者入口、CVA/IR-MAD代码；River原包/SFA实现/完整深度CD权重未确认。'),
    ('2.5','长时序','首轮已核','COLD/S-CCD/CCDC密集观测与LandTrendr年度协议分开；独立断点GT仍需补。'),
    ('2.5','点云','首轮已核','MultiChange3D资源/许可已查；M3C2/C2C对照；学习型权重待核；Vineyard无GT。'),
]
d['coverage'] = [dict(id=f'a{201+i}',section=s,item=n,status=st,note=note) for i,(s,n,st,note) in enumerate(coverage_rows)]

maps = []
def m(dataset, code, original, target, rule):
    maps.append(dict(dataset_id=dataset,source_code=code,source_semantic=original,candidate_target=target,rule=rule))
for code,name,target in [(0,'背景/未变化及其他','no_change_or_other'),(1,'道路变化','road_change'),(2,'建筑变化','building_change')]:
    m('levir-mci',code,name,target,'只在变化语义内投影；无完整地类/新增拆除方向')
for code,name,target,rule in [(0,'未变化','unchanged','不推断该处地类'),(1,'非植被地表','nonvegetated_surface','不能拆道路/裸地/硬化面'),(2,'树','tree_cover','不等同所有森林定义'),(3,'低植被','low_vegetation','不能拆草/作物'),(4,'水','water','不能直接代表新增淹水'),(5,'建筑','building','仅对应建筑语义'),(6,'运动场','playground','保留专类')]:
    m('second',code,name,target,rule)
for code,name,target,rule in [(0,'无信息','ignore','不得作背景真负样本'),(1,'人工地表','artificial_surface','不能拆道路/建筑'),(2,'农业','agriculture','不等于单时刻作物植被'),(3,'森林','forest','不等同单株树'),(4,'湿地','wetlands','不合并成水体'),(5,'水','water','需时间/边界对应')]:
    m('hrscd',code,name,target,rule)
for code,name,target in [(0,'未标注','ignore'),(1,'水','water'),(2,'草','grass'),(3,'建筑','building'),(4,'温室','greenhouse'),(5,'道路','road'),(6,'桥梁','bridge'),(7,'其他','other_preserved'),(8,'裸地','bare_land'),(9,'林地','woodland')]:
    m('hiucd',code,name,target,'保留源类别；温室/桥梁/其他不得未经规则合并')
for code,name,target in [(0,'未标注','ignore'),(1,'未变化','unchanged'),(2,'变化','changed')]:
    m('hiucd-change',code,name,target,'变化标签与地类标签编码独立；不是常见0/1二值')
m('clcd','binary','耕地变化','cropland_change','无去向，不能生成耕地→建成区GT')
m('qfabric','Road type','道路工程变化多边形','road_project_change','需绑定日期/状态，不等于任意新增道路像素')
m('forest-levir','pending','树Caption筛选子集，原Mask需核','unmapped_pending','不按名字自动生成森林变化GT')
d['semantic_mapping_draft'] = maps

d['findings'] = [
    {'title':'同架构多权重比网络名字更有意义','text':'TinyCD已有LEVIR/WHU具体文件；DDPM按数据集及时间步区分；BiFA六个任务文件确实存在。它们是候选资源，不是已证明最优。','source_ids':['tiny','ddpm','bifa']},
    {'title':'侧视建筑有可落地候选','text':'ChangerEx-R18提供S2Looking配置、模型入口及发布测试值；可作为侧视试点。BAN仍需精确任务文件。','source_ids':['changer','ban']},
    {'title':'二值不能自动填补语义变化缺口','text':'SECOND有MambaSCD-Tiny/Base；HRSCD/Hi-UCD数据定义清楚，但本轮未确认相应完整任务权重。BiFA/Changer二值输出不能替代。','source_ids':['mamba','hrscd','hi','bifa']},
    {'title':'森林、耕地与产品分开','text':'Forest-Chat有两份源域权重，但Trees子集需审原Mask；CLCD是耕地变化，GFC是产品，不应混成森林人工GT。','source_ids':['forest','crop','gfc']},
    {'title':'灾害工具先按输入和目标分支','text':'Kuro洪水SNUNet用SAR；Prithvi洪水用单期S2。L4S为单期滑坡，BBUnet为双期新增滑坡；ChangeOS与BRIGHT又区分RGB和光学-SAR。','source_ids':['kuro','prithvi-flood','bbunet','l4s','changeos','bright']},
    {'title':'公开基准也可能不能直接喂当前工具','text':'California已log/归一化；Italy是BMP；Ottawa单位待核。高光谱缺波长/FWHM时不能满足严格契约，点云还要统一坐标、单位及可见性。','source_ids':['california','irg','sar-data','hyper','3d']},
    {'title':'收集资源不等于证明精度提高','text':'本轮新增下载0、推理0、训练0。现有开发调用案例和既有单数据集比较，仍不能替代独立多数据集精度与调度收益验收。','source_ids':['local-six']},
]
d['priorities'] = [
    {'rank':1,'task':'T01','dataset':'LEVIR-CD / WHU-CD / S2Looking','candidates':'现有TinyCD-LEVIR＋TinyCD-WHU＋ChangerEx-R18-S2Looking；现有SNUNet-C16保留复核候选','reason':'任务相近且资源明确，先形成三类建筑域对照。','before_download':'核原始场景/地域拆分、训练重叠、权重许可与配置。','validation':'同域专用权重与固定源域checkpoint跨域测试分开；使用目标域训练权重取得高分不叫源模型泛化。'},
    {'rank':2,'task':'T03 / T06','dataset':'SYSU-CD / DSIFN-CD / CLCD','candidates':'BiFA任务权重＋现ChangeFormer-DSIFN；MambaBCD按资源备选','reason':'补混合地物和耕地变化，CLCD没有占地去向标签。','before_download':'选代表模型与场景，冻结RGB通道、裁片、标签定义。','validation':'按建筑/植被/施工/无变化分组，区分任务语义错误与模型漏检误检。'},
    {'rank':3,'task':'T05 / T08 / T09 / T10 / T11','dataset':'森林 / 洪水 / 火烧 / 滑坡 / 毁损','candidates':'Forest-Chat源域；Kuro FloodViT；WorldFloods/Prithvi；L4S U-Net；BRIGHT ChangeMamba','reason':'补不同模态与目标能力，不当通用CD互相替换。','before_download':'先有真实数据、独立GT和明确checkpoint/通道/时间/字典。','validation':'跨事件/地区，水域≠新增淹水、烧痕≠烈度、滑坡≠新增、定位≠等级分别评分。'},
    {'rank':4,'task':'T07 / T12–T18','dataset':'时序 / SAR / 异构 / 多高光谱 / 3D','candidates':'优先原有经典法与真实标准数据，补IR-MAD/C2C等对照','reason':'瓶颈多为数据元信息和GT，不只是模型数量。','before_download':'补单位/波段/波长/时间密度/坐标/有效区。','validation':'独立空间/事件留出；合成数据只检查链路，产品不循环证明自身。'},
]
d['validation_design'] = {
    'within_domain':'目标数据集专用权重，在合法独立测试划分复核，属于同域能力。',
    'cross_domain':'冻结源域checkpoint，不用目标测试GT调阈值；按事件/地区/原场景独立留出并审重叠。',
    'routing':'开发集建立可观察条件与规则，冻结后在留出集测；不允许用GT挑最优模型再声称在线选择。',
    'baselines':['固定单模型','固定多模型','在线规则选择/复核','Agent自适应选择/复核'],
    'metrics':'二值IoU/F1与无变化误报；语义类IoU/转移混淆；毁损定位及等级；时序断点日期误差；3D几何距离/显著性。另记成本、失败/拒绝与证据正确性，不混成一个总IoU。',
    'fallback':'所有候选无可靠证据时返回证据不足/转人工，不靠更长提示词虚构支持。',
}

# Idempotence: avoid repeating local source records when the report is rebuilt.
d['sources'] = list({s['id']:s for s in d['sources']}.values())
d['counts'] = {'task_capabilities':len({t for r in d['records'] for t in r['task_ids']}), 'dataset_product_resources':len(d['datasets']), 'combination_records':len(d['records']), 'source_records':len(d['sources']), 'checklist_items':len(d['coverage']), 'status_counts':dict(Counter(r['status_label'] for r in d['records']))}
DATA.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for name, rows, fields in [
    ('dataset-model-matrix.csv',d['records'],['id','task_ids','dataset_name','algorithm','status_label','priority','checkpoint','trained_on','evaluated_on','input','output_contract','local_status','decision_note','license','evidence_urls']),
    ('datasets.csv',d['datasets'],['id','name','tasks','modality','labels','input_contract','size_note','license','resource_status','source_ids']),
    ('coverage.csv',d['coverage'],['id','section','item','status','note']),
    ('semantic-mapping.csv',maps,['dataset_id','source_code','source_semantic','candidate_target','rule']),
]:
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})

jsdata=json.dumps(d,ensure_ascii=False).replace('<','\\u003c')
template=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第二阶段联合调研</title>
<style>body{margin:0;background:#f5f7f9;color:#182b39;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1360px;margin:auto;padding:32px}h1{font-size:27px;line-height:1.4;margin:0 0 12px}h2{margin-top:32px;font-size:21px}h3{font-size:17px;margin:6px 0}p{margin:8px 0}.muted,small{color:#526573}.note{background:#e8f0f5;border-left:4px solid #345e78;padding:16px}.stats{display:flex;flex-wrap:wrap;gap:28px;margin:24px 0}.stat strong{font-size:25px;display:block}.bar,nav{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}button,input,select{font:inherit;padding:7px 12px;border:1px solid #bccad3;border-radius:4px;background:white;color:inherit}button{cursor:pointer}button.active{background:#254f6a;color:white}input{min-width:260px}a{color:#225c84;text-decoration:none}a:hover{text-decoration:underline}.scroll{overflow:auto;background:white;border:1px solid #dce3e8}table{width:100%;border-collapse:collapse;min-width:840px;font-size:14px}td,th{padding:13px;border-bottom:1px solid #e1e7eb;vertical-align:top;text-align:left}th{background:#eef2f5;white-space:nowrap}td p{margin:3px 0}.tag{font-size:12px;background:#edf1f4;padding:2px 6px;border-radius:3px;display:inline-block}details{margin:10px 0}summary{cursor:pointer;font-weight:600}details .body{padding:12px 18px;background:white;border-left:2px solid #d4dee6}.finding{padding:16px 0;border-bottom:1px solid #d5dee5}.links a{display:inline-block;margin-right:12px;word-break:break-all}code{font-size:12px;word-break:break-all}.source{border-top:1px solid #dce3e8;padding:12px 0}.print-only{display:none}@media print{body{background:white}main{padding:0}nav,.bar{display:none}.scroll{overflow:visible}table{min-width:0}td,th{padding:6px}details .body{display:block}a{color:inherit}h2{break-after:avoid}}</style>
<main><p class="muted">2026-12-05 · 原清单第二阶段2.1–2.5 · 首轮资源核查</p><h1>多数据集、算法与具体权重联合调研</h1><p>先判断任务/输入/输出兼容，再检查具体权重，最后用独立数据验证。数据覆盖提供候选范围，不承诺自动提高准确率。</p>
<div class="note"><strong>本轮没有新增下载、推理、训练或MCP接入。</strong><p id="boundary"></p><p>本文件仅含资源调研。“未确认”指已查来源内没有足够证据，并非断言所有公开资源都不存在。</p></div><div class="stats" id="stats"></div>
<nav id="tabs"></nav><div id="content"></div><footer><p class="muted">原任务清单未改动。JSON/CSV可用于后续逐项核验，不是已投产Model Registry。所有链接核查日期为2026-12-05；网页存在不等于网盘实际下载成功。</p><p><a href="research.json">完整JSON</a> · <a href="dataset-model-matrix.csv">算法权重CSV</a> · <a href="datasets.csv">资源CSV</a> · <a href="coverage.csv">清单对照CSV</a> · <a href="semantic-mapping.csv">类别映射CSV</a></p></footer></main>
<script id="research-data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('research-data').textContent);const S=Object.fromEntries(D.sources.map(s=>[s.id,s]));const DS=Object.fromEntries(D.datasets.map(s=>[s.id,s]));
const esc=x=>String(x??'未核实').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const link=(url,label)=>/^https?:\/\//.test(url||'')?`<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(label||url)}</a>`:esc(label||url);
const links=ids=>`<span class="links">${ids.map(id=>link(S[id].url,id)).join(' ')}</span>`;
const tabs=['主要发现与优先级','算法/权重矩阵','数据集/产品','类别映射','原清单25项对照','来源证据'];let tab=0;
document.getElementById('boundary').textContent=D.status_warning;
document.getElementById('stats').innerHTML=[['18','任务能力'],[D.counts.dataset_product_resources,'数据集/产品/时序资源'],[D.records.length,'组合记录（含缺口/排除项）'],[D.sources.length,'来源记录']].map(([n,l])=>`<div class="stat"><strong>${n}</strong>${l}</div>`).join('');
function table(head,rows){return `<div class="scroll"><table><thead><tr>${head.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`}
function render(){document.getElementById('tabs').innerHTML=tabs.map((t,i)=>`<button class="${i===tab?'active':''}" data-tab="${i}">${t}</button>`).join('');document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{tab=Number(b.dataset.tab);render()});const el=document.getElementById('content');
if(tab===0){el.innerHTML='<h2>首轮结论</h2>'+D.findings.map(f=>`<section class="finding"><h3>${esc(f.title)}</h3><p>${esc(f.text)}</p>${links(f.source_ids)}</section>`).join('')+'<h2>优先候选与后续验证</h2>'+D.priorities.map(p=>`<details open><summary>${p.rank}. ${esc(p.dataset)} · ${esc(p.task)}</summary><div class="body"><p><strong>候选：</strong>${esc(p.candidates)}</p><p>${esc(p.reason)}</p><p><strong>下载前：</strong>${esc(p.before_download)}</p><p><strong>验证：</strong>${esc(p.validation)}</p></div></details>`).join('')+'<h2>证明可用性的边界</h2>'+Object.entries(D.validation_design).map(([k,v])=>`<p><strong>${esc(k)}：</strong>${esc(Array.isArray(v)?v.join(' / '):v)}</p>`).join('');}
if(tab===1){el.innerHTML='<h2>任务—数据集—算法/权重矩阵</h2><p>同一架构不同数据集/时间步分别记录。“官方入口”包含精确文件与仅文件夹两种情况，点开详情查看；没有新增算法加载验收。</p><div class="bar"><input id="q" placeholder="搜索模型、数据集、限制"><select id="task"><option value="">全部任务</option>'+[...new Set(D.records.flatMap(r=>r.task_ids))].sort().map(t=>`<option>${t}</option>`).join('')+'</select><select id="status"><option value="">全部状态</option>'+Object.entries(D.status_definitions).map(([k,v])=>`<option value="${k}">${esc(v)}</option>`).join('')+'</select><span id="count"></span></div><div id="rows"></div>';const update=()=>{const q=document.getElementById('q').value.toLowerCase(),t=document.getElementById('task').value,s=document.getElementById('status').value;const rows=D.records.filter(r=>(!t||r.task_ids.includes(t))&&(!s||r.status===s)&&JSON.stringify(r).toLowerCase().includes(q));document.getElementById('count').textContent=rows.length+' 条记录';document.getElementById('rows').innerHTML=rows.length?table(['任务/数据','算法与状态','具体权重/训练来源','选择建议与限制'],rows.map(r=>[esc(r.task_ids.join('/'))+'<br>'+esc(r.dataset_name)+'<br><small>'+r.id+' · '+r.priority+'</small>',`<strong>${esc(r.algorithm)}</strong><p class="tag">${esc(r.status_label)}</p><p>${esc(r.local_status)}</p>`,`${r.checkpoint?link(r.checkpoint.url,r.checkpoint.file||'作者目录入口（精确文件待核）'):'不适用或未确认'}<p><small>trained_on：${esc(r.trained_on?JSON.stringify(r.trained_on):'无监督/产品/未确认，不填造训练数据')}</small></p><details><summary>输入、输出与证据</summary><p>${esc(r.input)}</p><p>${esc(r.output_contract)}</p><p>${esc(r.license)}</p><p>${esc(r.evaluation_status)}</p>${r.publisher_reported_metrics?'<code>'+esc(JSON.stringify(r.publisher_reported_metrics))+'</code>':''}${links(r.source_ids)}</details>`,esc(r.decision_note)])):'<p>当前筛选没有匹配记录，请更换关键词或筛选条件。</p>'};['q','task','status'].forEach(id=>document.getElementById(id).oninput=update);update();}
if(tab===2){el.innerHTML='<h2>数据集、产品与时序资源</h2><p>这些条目包含人工标注数据、派生产品和教程时序，不是46个等价的人工GT数据集。</p>'+table(['资源/任务','模态与标签','输入与独立性限制','来源'],D.datasets.map(x=>[esc(x.name)+'<p>'+esc(x.tasks.join('/'))+'</p>',esc(x.modality)+'<p>'+esc(x.labels)+'</p>',esc(x.input_contract)+'<p>'+esc(x.size_note||'')+'</p><small>'+esc(x.independence||x.resource_status||x.quality_note||'')+'</small>',links(x.source_ids)]));}
if(tab===3){el.innerHTML='<h2>类别映射草案</h2><p>映射是可比性规则，未执行任何GT转换。未变化、无信息、其他地类和背景必须分开；无法细分的类别保留。</p>'+table(['数据/源编码','源语义','候选目标','规则'],D.semantic_mapping_draft.map(x=>[esc(x.dataset_id)+' / '+esc(x.source_code),esc(x.source_semantic),esc(x.candidate_target),esc(x.rule)]));}
if(tab===4){el.innerHTML='<h2>与原第二阶段25项任务对照</h2><p>“首轮已核”表示已经形成调研结论；不代表权重已下载、许可审计通过或场景精度验证完成。“部分确认”明确保留缺口，原清单未代勾。</p>'+table(['编号/章节','任务','本轮状态','结论/缺口'],D.coverage.map(x=>[x.id+' / '+x.section,esc(x.item),esc(x.status),esc(x.note)]));}
if(tab===5){el.innerHTML='<h2>来源与证据</h2><p>GitHub保存README blob SHA供后续比对，它不是checkpoint SHA256，也不是仓库commit。新文件未下载，所以不填造文件哈希。</p>'+D.sources.map(x=>`<section class="source"><strong>${esc(x.id)}</strong> · ${link(x.url,x.url)}<p>${esc(x.verification)} ${esc(x.note||'')}</p>${x.readme_blob_sha?'<code>README blob SHA: '+esc(x.readme_blob_sha)+'</code>':''}${x.local_file_sha256?'<code>既有记录文件 SHA256: '+esc(x.local_file_sha256)+'</code>':''}</section>`).join('');}
}render();
</script></html>'''
(ROOT/'report.html').write_text(template.replace('__DATA__',jsdata),encoding='utf-8')
(ROOT/'report-script.js').write_text(re.search(r'<script>\n(.*?)</script>',template,re.S).group(1),encoding='utf-8')
print(json.dumps(d['counts'],ensure_ascii=False))

canvas_data = {k:d[k] for k in ['date','title','counts','status_warning','status_definitions','findings','priorities','coverage','semantic_mapping_draft','validation_design']}
canvas_data['sources'] = {s['id']:s['url'] for s in d['sources']}
canvas_data['records'] = [{k:r.get(k) for k in ['id','task_ids','dataset_name','algorithm','status','status_label','priority','checkpoint','trained_on','input','output_contract','local_status','decision_note','source_ids']} for r in d['records']]
canvas_template = '''import { Stack, Row, H1, H2, H3, Text, TextInput, Select, Button, Table, Link, useCanvasState, useHostTheme } from "cursor/canvas";
const D = __DATA__;
export default function DatasetModelResearch() {
 const theme=useHostTheme();
 const [view,setView]=useCanvasState("phase2-view","findings");
 const [query,setQuery]=useCanvasState("phase2-query","");
 const [task,setTask]=useCanvasState("phase2-task","");
 const [status,setStatus]=useCanvasState("phase2-status","");
 const records=D.records.filter(r=>(!task||r.task_ids.includes(task))&&(!status||r.status===status)&&JSON.stringify(r).toLowerCase().includes(query.toLowerCase()));
 const sourceLinks=(ids:string[])=> <Row gap={12} wrap>{ids.map(id=><Link key={id} href={D.sources[id as keyof typeof D.sources]}>{id}</Link>)}</Row>;
 const options=[{value:"findings",label:"发现与建议"},{value:"matrix",label:"算法权重矩阵"},{value:"coverage",label:"原清单对照"},{value:"mapping",label:"类别映射"}];
 return <Stack gap={18} style={{padding:24,color:theme.text.primary,background:theme.bg.editor}}>
  <Text tone="secondary">2026-12-05 · 第二阶段2.1–2.5 · 首轮资源核查</Text>
  <H1>数据集、算法与具体权重联合调研</H1>
  <Text>覆盖提供候选范围。是否更准确，仍由独立数据和统一协议验证。</Text>
  <div style={{background:theme.fill.tertiary,padding:16}}><Text weight="semibold">没有新增下载、推理、训练或MCP接入</Text><Text size="small">{D.status_warning}</Text></div>
  <Row gap={32} wrap>{[[18,"任务能力"],[46,"数据集/产品/时序资源"],[92,"组合记录，含缺口和排除项"],[65,"来源记录"]].map(([n,label])=><Stack key={String(label)} gap={2}><Text weight="bold" style={{fontSize:22}}>{n}</Text><Text tone="secondary" size="small">{label}</Text></Stack>)}</Row>
  <Row gap={10} wrap>{options.map(x=><Button key={x.value} onClick={()=>setView(x.value)}>{view===x.value?"• ":""}{x.label}</Button>)}</Row>
  {view==="findings"&&<Stack gap={20}>
   <H2>首轮发现</H2>
   {D.findings.map(f=><section key={f.title} style={{paddingBottom:14,borderBottom:`1px solid ${theme.stroke.secondary}`}}><H3>{f.title}</H3><Text>{f.text}</Text>{sourceLinks(f.source_ids)}</section>)}
   <H2>优先候选</H2>
   {D.priorities.map(p=><details key={p.rank} open={p.rank===1}><summary style={{cursor:"pointer",fontWeight:600}}>{p.rank}. {p.dataset} · {p.task}</summary><div style={{padding:14}}><Text>{p.candidates}</Text><Text tone="secondary">{p.reason}</Text><Text>下载前：{p.before_download}</Text><Text>验证：{p.validation}</Text></div></details>)}
   <H2>验证与调度边界</H2><Text>{D.validation_design.cross_domain}</Text><Text>{D.validation_design.routing}</Text><Text>对照方案：{D.validation_design.baselines.join(" / ")}</Text>
  </Stack>}
  {view==="matrix"&&<Stack gap={14}>
   <H2>任务—数据集—算法/权重矩阵</H2><Text tone="secondary">同架构不同任务权重分别登记；入口可见不代表文件已加载。点击详情查看输入限制。</Text>
   <Row gap={10} wrap><TextInput value={query} onChange={setQuery} placeholder="搜索算法、数据集或限制"/><Select value={task} onChange={setTask} options={[{value:"",label:"全部任务"},...Array.from({length:18},(_,i)=>{const t="T"+String(i+1).padStart(2,"0");return {value:t,label:t};})]}/><Select value={status} onChange={setStatus} options={[{value:"",label:"全部状态"},...Object.entries(D.status_definitions).map(([value,label])=>({value,label}))]}/></Row>
   <Text tone="secondary">当前匹配 {records.length} 条</Text>
   {records.length>0&&<Table headers={["任务 / 数据","算法与资源状态","具体权重","选择建议与证据"]} rows={records.map(r=>[
    <Stack gap={4}><Text>{r.task_ids.join(" / ")}</Text><Text weight="semibold">{r.dataset_name}</Text><Text tone="tertiary" size="small">{r.id} · {r.priority}</Text></Stack>,
    <Stack gap={6}><Text weight="semibold">{r.algorithm}</Text><Text>{r.status_label}</Text><Text tone="secondary" size="small">{r.local_status}</Text></Stack>,
    <Stack gap={6}>{r.checkpoint?.url?<Link href={r.checkpoint.url}>{r.checkpoint.file||"作者目录；具体文件待核"}</Link>:<Text tone="secondary">不适用或未确认</Text>}<details><summary style={{cursor:"pointer"}}>输入/输出/训练来源</summary><Text size="small">{r.input}</Text><Text size="small">{r.output_contract}</Text><Text size="small">{r.trained_on?JSON.stringify(r.trained_on):"无监督/产品/未确认；不虚填训练数据"}</Text></details></Stack>,
    <Stack gap={8}><Text>{r.decision_note}</Text>{sourceLinks(r.source_ids)}</Stack>
   ])}/>}
  </Stack>}
  {view==="coverage"&&<Stack gap={12}><H2>原清单第二阶段25项对照</H2><Text>“首轮已核”表示形成资源结论；不是完成下载、精度或阶段三全量审计。原清单没有代勾。</Text><Table headers={["编号","任务","本轮状态","结论与缺口"]} rows={D.coverage.map(x=>[x.id+" / "+x.section,x.item,x.status,x.note])}/></Stack>}
  {view==="mapping"&&<Stack gap={12}><H2>类别映射草案</H2><Text>没有执行标签转换。无信息、未变化、其他地类和背景分别保留；不可细分的类别不强行映射。</Text><Table headers={["数据/源编码","源语义","候选目标","规则"]} rows={D.semantic_mapping_draft.map(x=>[x.dataset_id+" / "+x.source_code,x.source_semantic,x.candidate_target,x.rule])}/></Stack>}
  <Text tone="tertiary" size="small">来源为作者项目、发布者模型卡/数据页及既有本机来源记录。完整数据与资源限制见项目reports/dataset-model-research-20261205/report.html。</Text>
 </Stack>;
}
'''
(ROOT/'dataset-model-research.canvas.tsx').write_text(canvas_template.replace('__DATA__',json.dumps(canvas_data,ensure_ascii=False)),encoding='utf-8')
