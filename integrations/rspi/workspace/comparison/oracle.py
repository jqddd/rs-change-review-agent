"""A post-hoc fixed position reference for sensitivity only. Requires scored test labels."""
from paired import *
from itertools import combinations

def fixed_oracle(ok,g,selected,paired):
    # A fixed permutation always chooses the first two valid locations.
    # At any prefix, which scenes still need a slot depends on the set, not prefix order.
    # Hence the maximum gain over all 16! orders can be computed exactly by subset DP.
    n=len(ok)
    pow2=1<<np.arange(16)
    capacity=np.minimum(ok.sum(axis=1),2)
    flags=np.arange(65536)
    bits=(flags[:,None]&pow2)>0
    unique,ids=np.unique(ok,axis=0,return_inverse=True)
    active=bits.astype(np.int16)@unique.astype(np.int16).T<np.minimum(unique.sum(axis=1),2)
    by_type=np.array([g[ids==i].sum(axis=0) for i in range(len(unique))])
    increments=active.astype(np.int64)@by_type
    values=np.full(65536,-1<<50,dtype=np.int64)
    values[0]=0
    prev=np.full(65536,-1,dtype=np.int16)
    for slot in flags[1:]:
        chosen=np.flatnonzero(bits[slot])
        other=slot^pow2[chosen]
        score=values[other]+increments[other,chosen]
        best=score.argmax()
        values[slot]=score[best]
        prev[slot]=chosen[best]
    slot=65535
    order=[]
    while slot:
        next_id=int(prev[slot])
        order.append(next_id)
        slot^=1<<next_id
    order.reverse()
    keep=np.zeros_like(ok)
    for i in order: keep[:,i]=ok[:,i]&(keep.sum(axis=1)<2)
    check(np.array_equal(keep.sum(axis=1),capacity) and (keep*g).sum()==values[-1],"fixed bound logic")
    # For bootstrap sensitivity, make the fixed competitor even stronger by giving it
    # the best possible per-image fallback if either of its two positions is unavailable.
    table=[]
    for a,b in combinations(range(16),2):
        used=ok[:,[a,b]].sum(axis=1)
        left=capacity-used
        pay=g[:,[a,b]].sum(axis=1)
        other=ok.copy()
        other[:,[a,b]]=False
        best=np.sort(np.where(other,g,-10**9),axis=1)[:,::-1][:,:2]
        table.append(pay+np.where(np.arange(2)<left[:,None],best,0).sum(axis=1))
    values_free=np.stack(table,axis=1)
    check(values_free.sum(axis=0).max()>=values[-1],"upper bound")
    info=dict(order=order,gain=int(values[-1]),free_backup_gain=int(values_free.sum(axis=0).max()),
              free_backup_advantage=int((selected*g).sum()-values_free.sum(axis=0).max()))
    for name,w in paired.w.items():
        extra=w@((selected*g).sum(axis=1))-(w@values_free).max(axis=1)
        info[name+"_adaptive_minus_best_free"]=interval(extra)
    return keep,info
