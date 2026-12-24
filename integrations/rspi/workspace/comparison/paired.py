"""Paired micro-metric contrasts with resampling at scene or geography level."""
from evidence import *
import math
def coordinates(n,km=3):
    loc=load(D.parents[1]/"review-gain-20261222/data/coords.json")
    coords=[]
    for i in range(n):
        w,t,e,b=loc[f"test_{i+1}.png"]
        coords.append((math.radians((w+e)/2),math.radians((t+b)/2)))
    lon,lat=np.array(coords).T
    f=lambda a:np.sin((a[:,None]-a[None,:])/2)**2
    km_dist=12742*np.arcsin(np.sqrt(f(lat)+np.outer(np.cos(lat),np.cos(lat))*f(lon)))
    groups=np.arange(n)
    for j,k in zip(*np.where(km_dist<=km)):
        groups[groups==groups[k]]=groups[j]
    return np.unique(groups,return_inverse=True)[1]

def summary(c):
    tp,fp,fn=np.moveaxis(np.asarray(c),-1,0)
    def ratio(x,y):
        return np.divide(x,y,out=np.zeros_like(x,dtype=float),where=y>0)
    return {"TP":tp,"FP":fp,"FN":fn,"errors":fp+fn,"precision":ratio(tp,tp+fp),
            "recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn),"iou":ratio(tp,tp+fp+fn)}

def metrics(c):
    return {k:v.item() for k,v in summary(c.sum(axis=(0,1))).items()}

def weights(ids,seed=20261223):
    groups=np.unique(ids)
    check(np.array_equal(groups,np.arange(len(groups))),"noncontiguous group ID")
    w=np.random.default_rng(seed).multinomial(len(groups),np.ones(len(groups))/len(groups),5000)
    return w[:,ids]

def interval(x):
    return np.quantile(x,[.025,.975]).tolist()

class Paired:
    def __init__(self,gid):
        self.w={"scene":weights(np.arange(len(gid))),"geo3km":weights(gid)}
    def compare(self,reference,proposal):
        a,b=map(lambda c:c.sum(axis=1),(reference,proposal))
        d=errors(a)-errors(b)
        m1,m2=metrics(reference),metrics(proposal)
        point=dict(saved=d.sum().item(),f1pp=100*(m2["f1"]-m1["f1"]),ioupp=100*(m2["iou"]-m1["iou"]),
                better=int((d>0).sum()),worse=int((d<0).sum()),tied=int((d==0).sum()),
                delta_fp=m2["FP"]-m1["FP"],delta_fn=m2["FN"]-m1["FN"],
                relative=d.sum().item()/m1["errors"])
        for name,w in self.w.items():
            lhs,rhs=summary(w@a),summary(w@b)
            saved=lhs["errors"]-rhs["errors"]
            point[name]=dict(saved=interval(saved),relative=interval(saved/lhs["errors"]),
                  per_parent=interval(saved/w.sum(axis=1)),f1pp=interval(100*(rhs["f1"]-lhs["f1"])),
                  ioupp=interval(100*(rhs["iou"]-lhs["iou"])),
                  delta_fp=interval(rhs["FP"]-lhs["FP"]),delta_fn=interval(rhs["FN"]-lhs["FN"]))
        return point
