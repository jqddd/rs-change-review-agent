"""T01 image/profile-based model selection. A model decision cannot run arbitrary tools."""
import base64
import hashlib
import json
from collections import Counter
from math import dist, isfinite
from pathlib import Path

from agent_framework import building_reference as ref

TRACKS = ('native256','research256','context1024')
SYSTEM = """你是建筑变化检测选模助手。目标是提高前景F1并降低漏检和误报。每种输入条件独立选一个配置。
根据能力画像、当前双期影像统计、近邻分布以及提供的影像（如有）自行权衡。参考域只是相似性线索，不代表当前数据来源。
注意样本量、稳定性和跨域风险。参考F1不是当前影像的实测值。若参考证据弱、候选均不可靠或不确定，仍给出首选并标记复核。
native256是原生256工具。research256额外允许实验裁片。context1024是假设具有真实母图时的选择，Changer使用整图后截取目标区域。
只返回一个JSON对象，键为请求中的比较条件名，每项为 {"model":"该条件中列出的配置名","review":true或false,"reason":"简短中文依据"}。
不要执行工具，不要返回代码。"""


def inputs_ready(profile,confirmed):
    status = profile.get('alignment',{}).get('status')
    return bool(profile.get('compatible_rgb_pair') and
                all(profile[p]['size']==[256,256] for p in ('before','after')) and
                (status=='aligned' or (status=='unknown' and confirmed)))


def evidence(policy,x,tracks):
    if len(x)!=12 or not all(isfinite(a) for a in x):
        raise ValueError('Invalid pair descriptors')
    fields = ('n','positive','negative','f1','iou','precision','recall','missed_pairs','false_alarm_pairs',
              'min_f1_without_one','max_f1_without_one')
    options = {}
    for track in tracks:
        t = policy['tracks'][track]
        point = [a/b for a,b in zip(x,t['scales'])]
        near = sorted((dist(point,r['x']),r['domain']) for r in t['points'])[:policy['parameters']['neighbors']]
        options[track] = dict(neighbors=dict(Counter(d for _,d in near)),distance=round(near[-1][0],4),
                              reference_distance_p95=round(t['radius'],4),models=t['models'])
    cards = {}
    for model in sorted({m for t in options.values() for m in t['models']}):
        card = policy['cards'][model]
        scores = {}
        for track in tracks:
            for domain,s in policy['tracks'][track]['profiles'].get(model,{}).items():
                scores[domain] = {k:round(s[k],4) if isinstance(s[k],float) else s[k] for k in fields}
        cards[model] = {k:card[k] for k in ('description','trained_on','input_size','mode','output_encoding')}
        cards[model]['reference'] = scores
    return dict(target='T01 建筑变化二值检测',cards=cards,conditions=options,
                statistics_order='亮度/对比度/熵/纹理的双期均值、绝对差，再依次是R-G和B-G的双期均值、绝对差',
                statistics=[round(a,6) for a in x])


def messages(policy,x,tracks=TRACKS,images=()):
    content = [{'type':'text','text':json.dumps(evidence(policy,x,tracks),ensure_ascii=False,
                                               allow_nan=False,separators=(',',':'))}]
    if images and len(images)!=2:
        raise ValueError('Expected a pair')
    for name,(path,expected) in zip(('T1','T2'),images):
        blob = Path(path).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=expected or len(blob)>8*1024**2:
            raise ValueError('Invalid or changed image')
        if blob.startswith(b'\x89PNG\r\n\x1a\n'):
            mime = 'png'
        elif blob.startswith(b'\xff\xd8\xff'):
            mime = 'jpeg'
        else:
            raise ValueError('Expected PNG or JPEG')
        url = f'data:image/{mime};base64,'+base64.b64encode(blob).decode('ascii')
        content.extend([{'type':'text','text':name},{'type':'image_url','image_url':{'url':url}}])
    return [{'role':'system','content':SYSTEM},{'role':'user','content':content}]


def decide(llm,policy,x,images=(),tracks=TRACKS):
    raw = llm.chat(messages(policy,x,tracks,images)).strip()
    if raw.startswith('```json') and raw.endswith('```'):
        raw = raw[7:-3].strip()
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = {}
    result = {}
    for track in tracks:
        row = parsed.get(track) if isinstance(parsed,dict) else None
        if (isinstance(row,dict) and row.get('model') in policy['tracks'][track]['models']
                and type(row.get('review')) is bool and isinstance(row.get('reason'),str) and row['reason'].strip()):
            result[track] = dict(model=row['model'],review=row['review'],reason=row['reason'][:500])
        else:
            result[track] = dict(model=None,review=True,reason='invalid_model_response')
    return result


def route(profile,selection,confirmed,policy,llm,send_images=False):
    stop = dict(primary=None,secondary=None,decision='manual_review')
    if not inputs_ready(profile,confirmed) or selection.get('task_id')!='T01':
        return dict(stop,reason='input_or_task_not_verified')
    cards = policy['cards']
    for m in policy['tracks']['native256']['models']:
        card = cards[m]
        spec = ref.BUILDING.get(card['tool'])
        if (not spec or spec['size']!=[256,256] or ref.approved_weights(spec)!=card['checkpoint_sha256']
                or not any(c['tool']==card['tool'] and c['status']=='precheck_passed'
                           and c['model_id']==card['model_id'] for c in selection['candidates'])):
            return dict(stop,reason='requires_both_verified_native_candidates')
    images = [(profile[p]['path'],profile[p]['sha256']) for p in ('before','after')] if send_images else []
    try:
        proposal = decide(llm,policy,ref.vector(profile),images,('native256',))['native256']
    except Exception as exc:
        return dict(stop,reason='agent_proposal_failed',error_type=type(exc).__name__)
    if proposal['model'] is None:
        return dict(stop,reason=proposal['reason'])
    card = cards[proposal['model']]
    return dict(primary=dict(tool=card['tool'],checkpoint_sha256=card['checkpoint_sha256']),secondary=None,
                decision='agent_choice',recommendation=proposal,reason=proposal['reason'],
                review_recommended=proposal['review'],images_sent=send_images)
