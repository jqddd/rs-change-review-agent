"""Optional T01 router. No test labels, dataset names from the caller, or neural dependencies."""
from collections import Counter
from math import ceil, dist, isfinite
from statistics import mean, pstdev

from agent_framework.domain_registry import (ROOT, BUILDING, MINIMUM_BUILDING_REFERENCE_F1,
                                             approved_weights, digest, read_json)

ARTIFACT = ROOT/'configs/agent/building-reference-v1.json'
LOCK = ROOT/'reports/building-balanced-20261213/v1/policy/lock.json'
FEATURES = ('brightness','contrast','entropy','texture')
PARAMS = dict(neighbors=5, votes=4, improvement=.05, distance_quantile=.95,
              minimum_f1=MINIMUM_BUILDING_REFERENCE_F1, scale_floor=.02)


def vector(profile):
    """MCP image-pair diagnostics only. Never use source paths, hashes or caller dataset_id."""
    phases = [profile[k] for k in ('before','after')]
    basic = [[float(p['features'][k]) for k in FEATURES] for p in phases]
    colors = [[float(b['mean'])/255 for b in p['statistics']] for p in phases]
    if any(len(rgb)!=3 for rgb in colors):
        raise ValueError('RGB statistics required')
    color_diff = [(r-g,b-g) for r,g,b in colors]
    values = ([mean(pair) for pair in zip(*basic)] +
              [abs(a-b) for a,b in zip(*basic)] +
              [mean(pair) for pair in zip(*color_diff)] +
              [abs(a-b) for a,b in zip(*color_diff)])
    if not all(isfinite(x) for x in values):
        raise ValueError('Nonfinite descriptors')
    return values


def metrics(rows, model):
    counts = [r['scores'][model] for r in rows]
    tp,fp,fn,tn = (sum(c[k] for c in counts) for k in ('tp','fp','fn','tn'))
    pos = [c for c in counts if c['tp']+c['fn']]
    neg = [c for c in counts if not c['tp']+c['fn']]
    return dict(n=len(rows),positive=len(pos),negative=len(neg),
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None, iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                missed_pairs=sum(c['tp']==0 for c in pos),
                false_alarm_pairs=sum(c['fp']>0 for c in neg),false_positive_pixels=fp,
                false_negative_pixels=fn,valid_pixels=tp+fp+fn+tn)


def fit(rows, models):
    """All fitted statistics, including the default, are recomputed inside every fold."""
    groups = {d:[r for r in rows if r['domain']==d] for d in sorted({r['domain'] for r in rows})}
    if not groups or any(len(g)<8 for g in groups.values()):
        raise ValueError('Too few reference pairs')
    summaries = {m:{d:metrics(g,m) for d,g in groups.items()} for m in models}
    if any(not s['positive'] or not s['negative'] for by_domain in summaries.values() for s in by_domain.values()):
        raise ValueError('Reference strata missing')
    averages = {m:mean(s['f1'] for s in scores.values()) for m,scores in summaries.items()}
    default = max(models,key=averages.get)
    for d,g in groups.items():
        # Same omitted pair for both candidates, so one large building cannot establish a switch.
        omissions = [g[:i]+g[i+1:] for i in range(len(g))]
        base = [metrics(sub,default)['f1'] or 0 for sub in omissions]
        for m in models:
            f = [metrics(sub,m)['f1'] or 0 for sub in omissions]
            summaries[m][d].update(min_f1_without_one=min(f),max_f1_without_one=max(f),
                                    min_gain_without_one=min(a-b for a,b in zip(f,base)))
    scales = [max(pstdev(column),PARAMS['scale_floor']) for column in zip(*(r['x'] for r in rows))]
    points = [dict(x=[x/s for x,s in zip(r['x'],scales)],domain=r['domain']) for r in rows]
    k = PARAMS['neighbors']
    radii = sorted(sorted(dist(p['x'],q['x']) for q in points if q is not p)[k-1] for p in points)
    return dict(models=list(models),default=default,macro_f1=averages,profiles=summaries,
                scales=scales,points=points,radius=radii[ceil(len(radii)*PARAMS['distance_quantile'])-1])


def recommend(fitted, x):
    if len(x)!=len(fitted['scales']) or not all(isfinite(v) for v in x):
        raise ValueError('Feature mismatch')
    v = [a/b for a,b in zip(x,fitted['scales'])]
    nearest = sorted((dist(v,p['x']),p['domain']) for p in fitted['points'])[:PARAMS['neighbors']]
    votes = Counter(d for _,d in nearest)
    group,n = votes.most_common(1)[0]
    scores = {m:g[group] for m,g in fitted['profiles'].items()}
    base = fitted['default']
    best = max(fitted['models'],key=lambda m:scores[m]['f1'])
    gain = scores[best]['f1']-scores[base]['f1']
    selected,flag = base,True
    if nearest[-1][0]>fitted['radius']:
        reason = 'outside_reference_range'
    elif n<PARAMS['votes']:
        reason = 'mixed_reference_neighbors'
    elif scores[best]['f1']<PARAMS['minimum_f1']:
        reason = 'weak_all_candidates'
    elif best==base:
        reason,flag = 'reference_supports_default',False
    elif gain<PARAMS['improvement'] or scores[best]['min_gain_without_one']<=0:
        reason = 'small_or_unstable_gain'
    else:
        selected,reason,flag = best,'stable_reference_gain',False
    return dict(model=selected,default=base,reason=reason,review_recommended=flag,neighbor_votes=dict(votes),
                kth_distance=nearest[-1][0],reference_radius=fitted['radius'],reference_group=group,
                local_leader=best,reference_gain=gain,minimum_gain=scores[best]['min_gain_without_one'],
                reference_f1={m:s['f1'] for m,s in scores.items()})


def load_policy():
    lock = read_json(LOCK)
    if digest(ARTIFACT)!=lock['artifact_sha256'] or digest(__file__)!=lock['router_sha256']:
        raise ValueError('Reference policy changed')
    obj = read_json(ARTIFACT)
    if obj['parameters']!=PARAMS or obj['version']!=1:
        raise ValueError('Invalid reference policy')
    return obj


def route(profile, selection, confirmed, policy):
    """Live single-detector route. Only the two native RGB256 endpoints can be used."""
    stop = dict(primary=None,secondary=None,decision='manual_review')
    if (not profile.get('compatible_rgb_pair') or
            any(profile[p]['size']!=[256,256] for p in ('before','after'))):
        return dict(stop,reason='requires_native_rgb256')
    status = profile['alignment']['status']
    if status!='aligned' and not (status=='unknown' and confirmed):
        return dict(stop,reason='alignment_not_confirmed_or_failed')
    if selection.get('task_id')!='T01':
        return dict(stop,reason='wrong_task')
    fitted = policy['tracks']['native256']
    result = recommend(fitted,vector(profile))
    model = result['model']
    card = policy['cards'][model]
    tool = card['tool']
    spec = BUILDING.get(tool)
    compatible = any(r['tool']==tool and r['status']=='precheck_passed' and
                     r.get('model_id')==card['model_id'] for r in selection['candidates'])
    if not compatible or not spec or spec['size']!=[256,256] or approved_weights(spec)!=card['checkpoint_sha256']:
        return dict(stop,reason='selected_checkpoint_or_tool_unavailable',recommendation=result)
    return dict(decision='reference_candidate',reason=result['reason'],recommendation=result,
                primary=dict(tool=tool,checkpoint_sha256=card['checkpoint_sha256']),secondary=None,
                review_recommended=result['review_recommended'],
                scope='Reference group describes visual similarity only. No dataset identification or accuracy guarantee.')
