"""Exact finite-pool comparison, all subsets, integer bounds only. Python 3.9+, no dependencies."""
from pathlib import Path
from itertools import combinations
import math,csv,sys,json,hashlib
BASE=Path(__file__).resolve().parent
def ensure(c):
    if not c:raise ValueError('input/comparison check failed')
def load():
    samples=[]
    with (BASE/'experience_input.csv').open(encoding='utf-8-sig')as f:
        for r in csv.DictReader(f):
            if r['group']!='history':continue
            ensure(int(r['number'])==len(samples)+1)
            row=[]
            for name in ('bifa','cf'):
                x,y,z,w=map(lambda col:int(r[name+'_'+col]),('tp','fp','fn','tn'))
                ensure(min(x,y,z,w)>=0 and x+y+z+w==65536)
                row.extend((2*x,2*x+y+z,x+z))
            ensure(row[2]==row[5])
            samples.append((row[0],row[1],row[3],row[4],row[2]))
    ensure(len(samples)==48 and all(s[-1]>0 for s in samples))
    return samples
def sorted_scores(rows,k,q,Q,scale=1024):
    # If pooled F1(A)<=t<=F1(B) in this interval, every nonnegative weighted
    # combination of these two relaxed sums must be nonpositive.
    coeff=[(Q*a-(q+1)*b,q*d-Q*c,i) for i,(a,b,c,d,_)in enumerate(rows)]
    left=0;right=scale;best=None
    while left<=right:
        m=(left+right)//2
        seq=sorted((m*x+(scale-m)*y,x-y,i)for x,y,i in coeff)
        lower=sum(s[0]for s in seq[:k])
        if best is None or lower>best[0]:best=(lower,m,seq)
        if lower>0:break
        if sum(s[1] for s in seq[:k])>0:left=m+1
        else:right=m-1
    # Using a suboptimal m could cost more work. It cannot change the exact counts.
    return best
def certify(rows,k,Q):
    weights=[]
    for q in range(Q):
        lower,m,_=sorted_scores(rows,k,q,Q)
        ensure(lower>0)
        weights.append(m)
    return dict(n=k,denominator=Q,scale=1024,weights=weights)
def verify_certificate(rows,proof):
    n=proof['n'];qmax=proof['denominator'];s=proof['scale']
    ensure(qmax==len(proof['weights']) and min(n,qmax,s)>0)
    for q,m in enumerate(proof['weights']):
        ensure(0<=m<=s)
        arr=sorted(m*(qmax*a-(q+1)*b)+(s-m)*(q*d-qmax*c) for a,b,c,d,pos in rows)
        ensure(sum(arr[:n])>0 and arr[n-1]>0)
    return n
def search(rows,k,Q,which=0):
    n=len(rows)
    total=math.comb(n,k);tie=loss=empty=examined=0
    witness=None
    if k<=4:
        for ids in combinations(range(n),k):
            a,b,c,d,pos=(sum(z) for z in zip(*(rows[i]for i in ids)))
            examined+=1
            if not pos:empty+=1;continue
            if a*d<b*c:
                loss+=1
                if witness is None:witness=[x+1 for x in ids]
            if a*d==b*c:tie+=1
    else:
        for q in range(Q):
            lower,m,order=sorted_scores(rows,k,q,Q)
            if lower>0:continue
            # Prefix sums give the smallest achievable score of any completion.
            seq=[(u,idx,*rows[idx][:4])for u,_,idx in order]
            prefix=[0]
            for x in seq:prefix.append(prefix[-1]+x[0])
            path=[0]*k
            def visit(i,r,budget,a,b,c,d):
                nonlocal loss,tie,examined,witness
                while i<=n-r and prefix[i+r]-prefix[i]<=budget:
                    w,num,x,y,z,h=seq[i]
                    path[r-1]=num+1
                    if r>1:visit(i+1,r-1,budget-w,a+x,b+y,c+z,d+h)
                    else:
                        examined+=1
                        left=(a+x)*(d+h);right=(c+z)*(b+y)
                        if left<=right:
                            # Each failing subset belongs to exactly one bucket, including the upper endpoint.
                            bucket=Q*(a+x)//(b+y) if which==0 else Q*(c+z)//(d+h)
                            if min(Q-1,bucket)==q:
                                if left==right:tie+=1
                                else:
                                    loss+=1
                                    if witness is None:witness=sorted(path)
                    i+=1
            visit(0,k,0,0,0,0,0)
    result=dict(n=k,total=total,bifa=total-loss-tie-empty,cf=loss,tie=tie,empty=empty)
    ensure(min(result.values())>=0)
    if witness:
        ensure(len(set(witness))==len(witness)==k and min(witness)>=1 and max(witness)<=n)
        a,b,c,d,pos=(sum(z)for z in zip(*(rows[i-1]for i in witness)))
        ensure(pos>0 and a*d<b*c)
    return result,witness,examined
def run(which):
    xs=load()
    if which==0:
        proof=certify(xs,15,2000)
        (BASE/'lower_bound.json').write_text(json.dumps(proof,separators=(',',':'))+'\n')
    else:proof=json.loads((BASE/'lower_bound.json').read_bytes())
    limit=verify_certificate(xs,proof)
    output=[];examples={}
    for k in range(1,len(xs)+1):
        if k<limit:
            r,idx,cost=search(xs,k,100 if which==0 else 157,which)
            if idx:examples[k]=idx
            print(k,r['cf'],r['tie'],r['empty'],'of',r['total'],'tested',cost,flush=True)
        else:r=dict(n=k,total=math.comb(48,k),bifa=math.comb(48,k),cf=0,tie=0,empty=0)
        output.append(r)
    ensure(sum(r['total']for r in output)==2**48-1 and len(examples)==limit-1)
    path=BASE/'exact_votes.csv'
    if which==0:
        with path.open('w',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
        (BASE/'counterexamples.json').write_text(json.dumps(examples,indent=2)+'\n')
    else:
        with path.open(encoding='utf-8-sig')as f:
            original=[{k:int(v)for k,v in z.items()}for z in csv.DictReader(f)]
        ensure(output==original)
        print('verified by different partition, including',output[11])
    return output
if __name__=='__main__':run(int('--crosscheck'in sys.argv))
