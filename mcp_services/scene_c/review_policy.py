"""Pure, label-free inference policy for the registered Scene C workbench."""
from __future__ import annotations
from hashlib import sha256
import numpy as np

METHODS=("uncertain","area","entropy","soft","edge")
HISTORY=(4,8,16,32,64)
COLUMNS=METHODS
def priority(key):
    return int.from_bytes(sha256(("scene-c-v1/"+key).encode()).digest()[:8],"big")

def features(p):
    if p.shape!=(256,256) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise ValueError("invalid base score map")
    m=p>.5
    q=np.minimum(p,1-p).astype("float64")
    entropy=-np.sum(q*np.log(np.maximum(q,1e-40))+(1-q)*np.log1p(-q))
    return np.asarray([np.count_nonzero((p>=.4)&(p<=.6)),m.sum(),float(entropy),q.sum(),
             (m[1:]!=m[:-1]).sum()+(m[:,1:]!=m[:,:-1]).sum()],np.float64)

def select(scores,ok,keys,k,*,pooled=False):
    scores=np.asarray(scores,dtype=float)
    ok=np.asarray(ok,dtype=bool)
    if scores.shape!=ok.shape or scores.ndim!=2 or scores.shape[1]!=16 or not np.isfinite(scores).all():
        raise ValueError("bad batch")
    if not (0<=k<=16) or len(keys)!=ok.size:
        raise ValueError("bad budget")
    ties=np.array([priority(key) for key in keys],np.uint64).reshape(ok.shape)
    take=np.zeros(ok.shape,bool)
    if pooled:
        capacity=int(np.minimum(ok.sum(axis=1),k).sum())
        order=np.lexsort((ties.ravel(),-np.where(ok,scores,-np.inf).ravel()))
        take.flat[order[:capacity]]=True
    else:
        order=np.lexsort((ties,-np.where(ok,scores,-np.inf)),axis=1)
        np.put_along_axis(take,order[:,:k],True,axis=1)
        take &= ok
    if (take&~ok).any() or take.sum()!=np.minimum(ok.sum(axis=1),k).sum():
        raise ValueError("budget error")
    return take

def score(X,method,library=None):
    if method in METHODS:
        return X[...,METHODS.index(method)]
    if method=="uniform":
        rank=np.arange(16,dtype=float)
        rank[[1,8]]=rank[[8,1]]
        return np.broadcast_to(-rank,X.shape[:2])
    if library is None:
        raise ValueError("historical policy requires a library")
    if method=="fixed":
        # Stable slot order also handles probes excluded by quality checks.
        return np.broadcast_to(-np.argsort(library["slots"]),X.shape[:2])
    if method=="history":
        return score(X,library["winner"])
    if method=="promotion":
        return score(X,library["promoted"],library)
    if method=="knn":
        old=np.log1p(np.asarray(library["archive"],float))
        y=np.asarray(library["benefit"],float)
        scale=old.std(axis=0)
        scale[scale<1e-9]=1
        points=np.log1p(X.reshape(-1,len(METHODS)))
        k=max(1,int(np.ceil(np.sqrt(len(y)))))
        out=[]
        for start in range(0,len(points),64):
            dist=np.square((points[start:start+64,None,:]-old[None,:,:])/scale).sum(axis=2)
            nearest=np.argsort(dist,axis=1,kind="stable")[:,:k]
            out.extend(y[nearest].mean(axis=1))
        return np.asarray(out).reshape(X.shape[:2])
    raise ValueError("unknown policy")

def choose(X,ok,keys,method,k,library=None,pooled=False):
    return select(score(X,method,library),ok,keys,k,pooled=pooled)
