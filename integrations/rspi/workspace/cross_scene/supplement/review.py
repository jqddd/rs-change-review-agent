"""After closing the ranking, verify all binary predictions and evaluate fixed budgets."""
from pathlib import Path
import sys, math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import HERE,D,FRESH,stamp,counts,sha,cm,write,logcsv,data
from rank import predictions
from PIL import Image,ImageChops
RANK="fce4229c4c5c46ce6bde5d08a38cd5bbb6176ad8f49b738a0360b99f48e22509"
def evaluate():
    reg=data(HERE/'ranking.json')
    assert sha(HERE/'ranks.csv')==RANK==reg['rank'] and sha(HERE/'rank.py')==reg['script']
    observed={r["id"]:r for r in cm.read(HERE,"ranks.csv")}
    assert len(observed)==966
    truth=data(stamp(D/'protocol/dsfresh.answers.json'))
    checked=counts(FRESH)
    assert truth.keys()==observed.keys()==checked.keys()
    npos=nauto=empties=empty_auto=hits=partial=0
    cand=[]
    for k,status,tool,img in predictions():
        obs=observed[k];g=truth[k]
        assert obs['tool']==tool and obs['status']==status
        target=Path(g['target'])
        assert target.resolve().is_relative_to(D/'answers') and sha(target)==g['target_sha256']
        with Image.open(img)as prediction,Image.open(target)as label:
            assert label.size==prediction.size==(g['size'],g['size'])
            a=prediction.convert('L');b=label.convert('L')
            total=int(obs['total'])
            assert a.histogram()[0]+a.histogram()[1]==total==b.histogram()[0]+b.histogram()[1]
            total_target=b.histogram()[1]
            positive=a.histogram()[1]
            assert positive==int(obs['area'])
            overlap=ImageChops.multiply(a.point(lambda z:255*z),b).histogram()[1]
            t=overlap;f=positive-t;n=total_target-t;u=total-t-f-n
            assert (t,f,n,u)==checked[k]['masks']['agent']
        npos+=bool(positive);nauto+=status=='completed'
        empties+=total_target==0
        if status=='completed' and positive:
            record={m:int(obs[m])for m in ("learned","smallest")}
            record.update(id=k,domain=g['domain'],true_pixels=total_target,estimated_pixels=positive,overlap=t,
               empty=int(total_target==0),hit=int(t>0),no_overlap=int(t==0),fp_empty=f if not total_target else 0)
            cand.append(record)
            empty_auto+=record['empty'];hits+=record['hit'];partial+=total_target>0 and t==0
    assert (nauto,empties,empty_auto)==(827,313,175) and len(cand)==reg['candidates']==827
    assert all(sorted(r[m]for r in cand)==list(range(1,828)) for m in ("learned","smallest"))
    assert len(cand)==hits+empty_auto+partial
    metrics=['empty','hit','no_overlap','fp_empty']
    totals={m:sum(r[m]for r in cand)for m in metrics}
    out=[]
    for percent in [0,5,10,20,30]:
        count=len(observed)*percent//100
        for method in ['learned','smallest','random']:
            if method=='random':
                qty={t:(v*count/len(cand)) for t,v in totals.items()}
            else:
                selected=[r for r in cand if r[method]<=count]
                assert len(selected)==count
                qty={m:sum(r[m] for r in selected)for m in metrics}
            out.append(dict(budget=percent,method=method,extra=count,total_review=966-nauto+count,
                       automatic=nauto-count,empty_deferred=qty['empty'],empty_automatic=empty_auto-qty['empty'],
                       matched_deferred=qty['hit'],matched_automatic=hits-qty['hit'],
                       unmatched_deferred=qty['no_overlap'],unmatched_automatic=totals['no_overlap']-qty['no_overlap'],
                       pixel_false_deferred=qty['fp_empty'],pixel_false_automatic=totals['fp_empty']-qty['fp_empty']))
    logcsv('budgets.csv',out);logcsv('review_cases.csv',cand)
    write('budgets.json',dict(rank=RANK,metrics=sha(HERE/'budgets.csv'),cases=sha(HERE/'review_cases.csv'),
      checked=len(observed),total_empty=empties,automatic_empty_alerts=empty_auto,auto=nauto,
      auto_positive_with_no_overlap_against_a_positive_target=partial,existing_review=966-nauto,
      results=out))
    for r in out:
        print(*[round(r[k],1) if isinstance(r[k],float) else r[k] for k in ['budget','method','extra','empty_deferred','empty_automatic','matched_deferred']])
if __name__=='__main__':evaluate()
