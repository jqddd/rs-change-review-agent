"""Small independent checker. Reads only the anonymised integer matrices, no external packages."""
from pathlib import Path
from fractions import Fraction
from operator import itemgetter
import csv,math,json
P=Path(__file__).resolve().parent
def read(name):
    with (P/name).open(encoding='utf-8-sig')as stream:return list(csv.DictReader(stream))
def doc(name):return json.loads((P/name).read_text())
def require(v):
    if not v:raise ValueError('proof or sample mismatch')
def stats(row,name):
    t,p,n,u=[int(row[name+'_'+tag])for tag in ('tp','fp','fn','tn')]
    require(t+p+n+u==65536 and min(t,p,n,u)>=0)
    return (t,p,n,u)
def f1(rows,name):
    t,p,n,u=[sum(z)for z in zip(*(stats(r,name)for r in rows))]
    require(t+n>0)
    return Fraction(2*t,2*t+p+n)
def verify():
    data=read('experience_input.csv')
    hist=[r for r in data if r['group']=='history']
    fresh=[r for r in data if r['group']=='fresh']
    require(len(hist)==48 and len(fresh)==100)
    for rows in (hist,fresh):require([int(r['number'])for r in rows]==list(range(1,len(rows)+1)))
    for r in data:
        a=stats(r,'bifa');b=stats(r,'cf')
        require(a[0]+a[2]==b[0]+b[2])
    require(all(sum(stats(r,'bifa')[::2])>0 for r in hist))
    examples=doc('counterexamples.json')
    for n in range(1,15):
        pick=examples[str(n)]
        require(len(pick)==n and len(set(pick))==n and min(pick)>=1 and max(pick)<=48)
        sample=[hist[j-1]for j in pick]
        require(f1(sample,'cf')>f1(sample,'bifa'))
    cert=doc('lower_bound.json')
    q=cert['denominator'];s=cert['scale']
    require(cert['n']==15 and len(cert['weights'])==q and q>0 and s>0)
    # At 15 or more samples the minimum sum is positive in every interval.
    # Independent Fraction implementation of the two bounds.
    for i,m in enumerate(cert['weights']):
        require(0<=m<=s)
        lower,upper=Fraction(i,q),Fraction(i+1,q)
        offsets=[]
        for row in hist:
            x,y,z,_=stats(row,'bifa');a,b,c,_=stats(row,'cf')
            slack=m*(2*x-upper*(2*x+y+z))+(s-m)*(lower*(2*a+b+c)-2*a)
            offsets.append(slack)
        offsets.sort()
        require(sum(offsets[:15])>0 and all(t>0 for t in offsets[15:]))
    table=read('exact_votes.csv')
    require(len(table)==48)
    for k,row in enumerate(table,1):
        require(int(row['n'])==k and int(row['total'])==math.comb(48,k))
        require(sum(int(row[t])for t in ('bifa','cf','empty','tie'))==int(row['total']))
        require((int(row['cf'])>0)==(k<15))
        if k>=15:require(int(row['bifa'])==int(row['total']))
    for row in read('history.csv'):
        if row['exact']=='True':
            item=table[int(row['n'])-1]
            require(item['bifa']==row['bifa'] and item['cf']==row['changeformer'] and item['empty']==row['empty']and item['tie']==row['tie'])
    print('历史 12 对及新图 100 对的 F1')
    for rows in (hist[:12],fresh):print('BiFA',format(float(f1(rows,'bifa')),'.6%'),'ChangeFormer',format(float(f1(rows,'cf')),'.6%'))
    print('1 至 14 对的反例和 15 至 48 对的下界验证通过。')
if __name__=='__main__':verify()
