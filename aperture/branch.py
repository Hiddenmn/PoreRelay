"""Aperture components and linear-time Gaussian messages on their inclusion forest.

A vertex i has an integer height h[i]>=0. Its path to the root lists the
nested connected components of {x: h[x]>=r} that contain i (r>=1).
Unchanged components are compressed, equal-level sites are activated
simultaneously. Zero-height sites are outside the forest."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numba import njit


@njit(cache=True)
def _root(parent,a):
    while parent[a]>=0:
        if parent[parent[a]]>=0:
            parent[a]=parent[parent[a]]
        a=parent[a]
    return a


@njit(cache=True)
def _index(h):
    d,m,n=h.shape
    # Flat padded order allows edges in all six directions.
    hw=m*n
    flat=h.ravel()
    N=len(flat)
    bins=np.zeros(int(flat.max())+2,np.int32)
    for t in flat:
        if t>0:
            bins[int(t)+1]+=1
    for i in range(1,len(bins)):
        bins[i]+=bins[i-1]
    count=bins[-1]
    offsets=bins.copy()
    order=np.empty(count,np.int32)
    for i in range(N):
        a=flat[i]
        if a>0:
            order[offsets[a]]=i
            offsets[a]+=1
    parent=np.full(N,-1,np.int32)
    top=np.full(N,-1,np.int32)
    belong=np.full(N,-1,np.int32)
    first=np.full(count,-1,np.int32)
    up=np.full(count,-1,np.int32)
    lev=np.empty(count,np.int32)
    todo=np.empty(count,np.int32)
    total=0
    for t in range(len(bins)-2,0,-1):
        a,b=bins[t],bins[t+1]
        if a==b:
            continue
        nc=0
        # During the level's unions, retain the previous top of every
        # affected component once. No parent is set until ties close.
        for k in range(a,b):
            i=order[k]
            p=_root(parent,i)
            for j in (i-1,i+1,i-n,i+n,i-hw,i+hw):
                if flat[j]<t or (flat[j]==t and j>i):
                    continue
                q=_root(parent,j)
                if p==q:
                    continue
                if top[p]>=0:
                    todo[nc]=top[p]
                    nc+=1
                    top[p]=-1
                if top[q]>=0:
                    todo[nc]=top[q]
                    nc+=1
                    top[q]=-1
                if parent[p]>parent[q]:
                    p,q=q,p
                parent[p]+=parent[q]
                parent[q]=p
        for k in range(a,b):
            i=order[k]
            r=_root(parent,i)
            if top[r]<0:
                top[r]=total
                lev[total]=t
                first[total]=i
                total+=1
            belong[i]=top[r]
        for a0 in range(nc):
            j=todo[a0]
            up[j]=top[_root(parent,first[j])]
    return belong.reshape(h.shape)[1:-1,1:-1,1:-1].copy(),up[:total].copy(),lev[:total].copy()


@njit(cache=True)
def _messages(up,q,r,b):
    """Independent innovations of variance q; r observation precisions, b multiple natural scores."""
    n=len(up)
    w=r.copy()
    z=b.copy()
    a=np.empty_like(w)
    v=np.empty_like(w)
    for j in range(n):
        p=up[j]
        a[j]=1./(1.+q[j]*w[j])
        if p>=0:
            w[p]+=a[j]*w[j]
            for k in range(z.shape[1]):
                z[p,k]+=a[j]*z[j,k]
    for j in range(n-1,-1,-1):
        p=up[j]
        v[j]=q[j]*a[j]
        for k in range(z.shape[1]):
            z[j,k]*=q[j]*a[j]
        if p>=0:
            v[j]+=a[j]*a[j]*v[p]
            for k in range(z.shape[1]):
                z[j,k]+=a[j]*z[p,k]
    return z,v


@dataclass
class Tree:
    node: np.ndarray
    parent: np.ndarray
    level: np.ndarray

    def __len__(self):
        return len(self.level)

    @property
    def span(self):
        a=np.r_[self.level,0]
        return self.level-a[self.parent]

    def totals(self,x):
        a=self.node
        return np.bincount((a+1).ravel(),weights=np.broadcast_to(x,a.shape).ravel(),minlength=1+len(self))[1:]

    def restore(self,x,missing=0.):
        return np.asarray(np.r_[x,missing])[self.node]

    def solve(self,q,r,b):
        q=np.ascontiguousarray(q,dtype=b.dtype)
        assert q.ndim==r.ndim==1 and b.ndim==2 and len(q)==len(r)==len(b)==len(self)
        return _messages(self.parent,q,r,b)

    def moments(self,y,seen,scale=32.):
        """Auxiliary zero-root-prior ridge regression, for diagnostics."""
        q=self.span/scale
        r=self.totals(seen)
        b=np.stack([self.totals(y*seen),r],1)
        z,v=self.solve(q,r,b)
        return np.stack([self.restore(z[:,0]),self.restore(z[:,1]),self.restore(v)])


def tree(h):
    h=np.asarray(h)
    assert h.ndim==3 and h.min()>=0 and h.max()<32767
    return Tree(*_index(np.pad(np.ascontiguousarray(h,dtype='i2'),1)))


def dense(L,q):
    n=len(q)
    a=np.eye(n)
    for i in range(n-1,-1,-1):
        if L.parent[i]>=0:
            a[i]+=a[L.parent[i]]
    return (a*q)@a.T


def exercise():
    from scipy.ndimage import label
    rng=np.random.default_rng(2041)
    for j in range(44):
        h=rng.integers(0,1+j%9,(4,5,7))
        h[rng.random(h.shape)<j/72]=0
        L=tree(h)
        assert np.array_equal(L.node<0,h==0)
        assert np.array_equal(L.restore(L.level),h)
        assert np.all(L.span>0)
        assert np.all((L.parent<0)|(L.parent>np.arange(len(L))))
        q=L.span.astype('f8')
        s=dense(L,q)
        K=np.zeros((h.size,h.size))
        for r in range(1,h.max()+1):
            lab=label(h>=r)[0].ravel()
            K+=((lab[:,None]==lab[None,:])&(lab[None,:]>0))
        A=np.pad(s,((0,1),(0,1)))
        k=L.node.ravel()
        assert np.array_equal(A[k[:,None],k[None,:]],K)
        if not len(L):
            continue
        q=rng.uniform(.001,1,len(L))*q
        r=rng.uniform(0,3,len(L))*(rng.random(len(L))>.36)
        b=rng.normal(size=(len(L),5))
        z,v=L.solve(q,r,b)
        cov=np.linalg.inv(np.linalg.inv(dense(L,q))+np.diag(r))
        assert np.allclose(z,cov@b,atol=1.e-10,rtol=1.e-10)
        assert np.allclose(v,np.diag(cov),atol=1.e-10,rtol=1.e-10)
        a,b=L.moments(h%2,h>2)[:2]
        assert a.min()>=0. and np.all(a<=b+1e-10) and b.max()<=1.+1.e-10
        R=tree(h[::-1].transpose(0,2,1))
        assert np.allclose(L.moments(h%2,h>2)[:,::-1].transpose(0,1,3,2),R.moments(
               (h%2)[::-1].transpose(0,2,1),(h>2)[::-1].transpose(0,2,1)))
    print('44 forests: all bottlenecks, tie invariance, posterior means and variances verified.')
