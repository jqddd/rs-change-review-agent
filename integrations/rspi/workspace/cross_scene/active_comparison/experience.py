"""Historical-set sampling. No provider data, LLM decision or model inference."""
from pathlib import Path
import random,hashlib,json,math,csv,itertools,collections
OUT=Path(__file__).resolve().parent
D=OUT.parent
A='rs_bifa_sysu_detect_changes';B='rs_changeformer_detect_mixed_changes'
SIZES=(1,2,3,4,6,8,12,16,24,32,48)
TRIALS=50_000
def doc(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def need(v,s):
    if not v:raise ValueError(s)
def pooled(items):
    return tuple(map(sum,zip(*items)))
def f1(row):
    tp,fp,fn,tn=row
    return 2*tp/(2*tp+fp+fn) if tp+fn else None
def vote(u,v):
    need(u[0]+u[2]==v[0]+v[2],'target mismatch')
    if not u[0]+u[2]:return 'empty'
    sign=u[0]*(2*v[0]+v[1]+v[2])-v[0]*(2*u[0]+u[1]+u[2])
    return 'bifa' if sign>0 else 'cf' if sign<0 else 'tie'
def history_pool():
    cfg=doc(D/'confirmation/history.json')
    labels={};frames={};parents={}
    for tag,file in [('first','dsmix'),('fresh','dsfresh')]:
        job=doc(D/'protocol'/(file+'.job.json'))
        e=D/'protocol'/(file+'.entries.json');y=D/'protocol'/(file+'.answers.json')
        need(sha(e)==job['entries'] and sha(y)==job['evidence_key'],'changed inputs')
        entries=doc(e);truth=doc(y)
        ids=[k for k in job['order']if truth[k]['domain']=='land256']
        labels[tag]=ids
        parents[tag]={truth[k]['parent']for k in ids}
        frames[tag]={entries[k]['pins'][entries[k]['inputs'][slot]]for k in ids for slot in ('before','after')}
        need(len(parents[tag])==len(ids) and len(frames[tag])==2*len(ids),'duplicate case')
    need(not (frames['first']&frames['fresh']) and not (parents['first']&parents['fresh']),'overlap')
    need(len(labels['first'])==48 and len(labels['fresh'])==100 and labels['first'][:12]==cfg['ids'],'history order changed')
    tab=D/'specialist/counts.csv'
    need(sha(tab)==doc(D/'specialist/evidence.json')['counts'],'unverified independent model results')
    raw={}
    with tab.open(encoding='utf-8-sig') as f:
        for x in csv.DictReader(f):
            if x['domain']!='land256':continue
            k=x['id']
            need(k in labels[x['panel']] and k not in raw,'unexpected row')
            a,b=(tuple(map(int,x[w].split('/')))for w in ('fixed_01','fixed_04'))
            need(len(a)==len(b)==4 and min(a+b)>=0 and sum(a)==sum(b)==65536 and a[0]+a[2]==b[0]+b[2],'incorrect grid')
            for suffix in ('02','03','05','06'):
                need(x['fixed_'+suffix]==x['fixed_'+('01' if int(suffix)<4 else '04')],'unstable detector')
            raw[k]=(a,b)
    need(len(raw)==148,'missing prediction')
    return cfg,[[raw[k] for k in labels[g]] for g in ('first','fresh')],sha(tab)
def evaluate():
    h,(data,holdout),source=history_pool()
    totals=lambda seq:tuple(pooled(pair[t] for pair in seq)for t in (0,1))
    # The history decision and all resampling votes are settled before scoring the second set.
    reference=totals(data[:12])
    for tool,counts in zip((A,B),reference):
        need(list(counts)==h['counts'][tool] and round(f1(counts),6)==h['f1'][tool],'cannot reproduce 12-pair report')
    results=[]
    for n in SIZES:
        ways=math.comb(len(data),n)
        exact=ways<=200_000
        seed=20261224+n
        rng=random.Random(seed)
        samples=itertools.combinations(data,n)if exact else (rng.sample(data,n)for _ in range(TRIALS))
        s=collections.Counter(vote(*totals(g)) for g in samples)
        count=sum(s.values());need(count==(ways if exact else TRIALS),'sample count')
        prefix=totals(data[:n])
        results.append(dict(n=n,exact=exact,seed='' if exact else seed,sets=count,bifa=s['bifa'],changeformer=s['cf'],tie=s['tie'],empty=s['empty'],
            share_bifa=s['bifa']/count,share_cf=s['cf']/count,undecided=(s['tie']+s['empty'])/count,
            prefix_vote=vote(*prefix),prefix_bifa=f1(prefix[0]),prefix_changeformer=f1(prefix[1])))
    v,w=totals(holdout)
    fb,fc=map(f1,(v,w));gap=fb-fc
    data=dict(counts_sha256=source,history_sha256=sha(D/'confirmation/history.json'),protocol=sha(OUT/'经验样本方案.md'),
              n=48,test=100,checked_origin=reference,reference_votes=results,evaluation=dict(bifa=v,cf=w,bifa_f1=fb,cf_f1=fc,difference=gap,full_effect=gap/10))
    (OUT/'history.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    with (OUT/'history.csv').open('w',encoding='utf-8-sig',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(results[0]));wr.writeheader();wr.writerows(results)
    r=next(x for x in results if x['n']==12)
    p=['# 用多少历史样例来选择检测器','',
       f"原计划按混排顺序取前 12 对。重新合并像素后，BiFA-SYSU 的变化 F1 为 {f1(reference[0]):.2%}，ChangeFormer-DSIFN 为 {f1(reference[1]):.2%}，与原有记录一致。把相同的选模规则用于 5 万次重新抽取的 12 对历史图，{r['share_bifa']:.2%} 会选 BiFA-SYSU。",'',
       f"在另 100 对同规格新图上，两者 F1 分别为 {fb:.2%} 和 {fc:.2%}。假定其他任务和目标识别全部相同，仅把这里的 ChangeFormer 换成 BiFA，五类等权宏 F1 的变化为 {gap*10:+.2f} 个百分点。综合变化本身只占五分之一权重，该输入规格又只占其中一半。",'',
       '| 历史图像对数 | 抽样方式 | 组数 | 选 BiFA | 选 ChangeFormer | 未作选择 |',
       '|---:|---|---:|---:|---:|---:|']
    for z in results:p.append(f"| {z['n']} | {'全枚举' if z['exact'] else '不放回抽样'} | {z['sets']:,} | {z['share_bifa']:.2%} | {z['share_cf']:.2%} | {z['undecided']:.2%} |")
    p+=['','未作选择包括历史样例没有变化前景和两者持平。这些情况不计作任一工具获胜。抽样时每组内部不重复选图，组间可以重叠。','',
        '这项事后检查限定在已登记的两种合法候选。历史池来自 48 对图，测试池为同一公开数据源的另外 100 对。核对过两组输入摘要和母图编号，没有重复。没有跨地区保证，也无法凭此隔离提示改动和经验库各自的贡献。','',
        '[检查方案](经验样本方案.md) · [逐档结果](history.csv) · [混淆计数](history.json) · [复算脚本](experience.py)']
    (OUT/'经验库敏感性.md').write_text('\n'.join(p)+'\n')
    print('history',r)
    print('test',fb,fc,gap/10)
if __name__=='__main__':evaluate()
