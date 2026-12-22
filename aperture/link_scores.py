"""Score actual oil connections as a function of the probability cutoff.

At a cutoff t the two inner faces are fixed and only sites of p>=t can be
traversed in the gap. A decreasing sweep therefore gives each opposing pair
its maximum achievable minimum site score, with ties grouped together.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def root(u,a):
    while u[a]>0:
        p=u[a]
        if u[p]>0:
            u[a]=u[p]
        a=p
    return a

@njit(cache=True)
def unions(v,order,deltas,term,n,nr):
    size=v.size
    uf=np.zeros(size,np.int32)
    first=np.full(size,-1,np.int32)
    nxt=np.full(n+nr,-1,np.int32)
    for j,k in enumerate(term):
        first[k]=j
    out=np.zeros((n,nr),np.float32)
    left=n*nr
    if left==0:return out
    for k in order:
        value=v[k]
        if value<=0.:break
        uf[k]=-1
        a=k
        for d in deltas:
            q=k+d
            if not uf[q]:continue
            b=root(uf,q)
            if a==b:continue
            if uf[a]>uf[b]:
                a,b=b,a
            uf[a]+=uf[b]
            uf[b]=a
            i,j=first[a],first[b]
            if j<0:continue
            if i<0:
                first[a]=j
                continue
            # Pairs in the two lists were disconnected above this level.
            while True:
                j=first[b]
                while j>=0:
                    if i<n and j>=n:
                        out[i,j-n]=value
                        left-=1
                    if j<n and i>=n:
                        out[j,i-n]=value
                        left-=1
                    j=nxt[j]
                if nxt[i]<0:break
                i=nxt[i]
            nxt[i]=first[b]
            if left==0:return out
    return out

def sweep(lo,hi,ia,ib,p):
    # One layer of permanently inactive padding removes boundary special cases.
    assert p.shape[1:]==lo.shape==hi.shape and p.ndim==3 and np.isfinite(p).all()
    assert p.min()>=0. and p.max()<=1.
    assert np.all(lo.ravel()[ia]) and np.all(hi.ravel()[ib])
    g,h,w=p.shape
    v=np.zeros((g+4,h+2,w+2),np.float32)
    v[1,1:-1,1:-1]=lo
    v[-2,1:-1,1:-1]=hi
    v[2:-2,1:-1,1:-1]=p
    row=w+2
    plane=(h+2)*row
    def linear(a,z):
        return z*plane+(a//w+1)*row+(a%w+1)
    t=np.r_[linear(ia,1),linear(ib,g+2)].astype('i4')
    v=v.ravel()
    where=np.flatnonzero(v>0.).astype('i4')
    # All positive half values sort identically as unsigned integers.
    if p.dtype==np.float16:
        key=v[where].astype('f2').view('u2')
    else:key=v[where]
    order=where[key.argsort(kind='stable')[::-1]]
    return unions(v,order,np.asarray([-plane,-row,-1,1,row,plane]),t,len(ia),len(ib))

def evaluate(lo,hi,a,b,y,p):
    from aperture.measure import connections
    actual=connections(lo,y,hi,a,b)
    levels=sweep(lo,hi,a,b,p)
    common=sweep(lo,hi,a,b,np.where(y,p,np.zeros((),dtype=p.dtype)))
    assert (common<=levels).all()
    assert not (common[~actual]>0.).any()
    assert np.array_equal(levels>=.5,connections(lo,p>=.5,hi,a,b))
    assert np.array_equal(common>=.5,connections(lo,y&(p>=.5),hi,a,b))
    return dict(actual=actual,score=levels,shared=common)

def curve(a,v):
    # Full average precision, no interpolation. All ties enter at once.
    order=np.argsort(-v,kind='stable')
    v,a=v[order],a[order]
    end=np.r_[v[:-1]!=v[1:],True]
    true=a.cumsum()[end]
    count=np.arange(1,len(v)+1)[end]
    return v[end],true/count,true/a.sum()

def summary(values):
    a,p,b=[np.concatenate([d[k].ravel() for d in values]) for k in ('actual','score','shared')]
    assert a.any() and (~a).any()
    v,pre,rec=curve(a,p)
    ap=np.dot(pre,np.diff(np.r_[0.,rec]))
    maj=p>=.5
    return dict(n=len(a),positive=int(a.sum()),linked=int((maj&a).sum()),spurious=int((maj&~a).sum()),
                shared=int((b>=.5).sum()),ap=100.*ap,through=float(b[a].mean()),
                paired=float(p[a].mean()),other=float(p[~a].mean()))
