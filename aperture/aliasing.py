"""Which opening-level components have indistinguishable access to the end bands?"""
from __future__ import annotations
import numpy as np
from .branch import tree
from .exposure import levels
from .twins import Pairs


def first(parent,observations):
    """Single ascending/descending pass; the shared null has index n."""
    n=len(parent)
    assert observations.ndim==1 and np.all((observations>=0)&(observations<n))
    assert np.all((parent<0)|(parent>np.arange(n)))
    marked=np.zeros(n+1,bool)
    marked[observations]=True
    for i,p in enumerate(parent):
        if p>=0 and marked[i]:marked[p]=True
    key=np.full(n+1,n,'i4')
    for i in range(n-1,-1,-1):
        key[i]=i if marked[i] else key[parent[i]]
    return key[:n]


def count(dry,fields,observed,reference,analytical):
    a=tree(levels(fields))
    needed=(a.node>=0)
    band=(observed>0)&needed
    assert not np.any(observed[8:-8]) and observed.shape==dry.shape==(48,352,352)
    assert reference.shape==analytical.shape==(32,320,320)
    marked=a.node[band]
    allkey=first(a.parent,marked)
    ends=[7,40]
    thin=first(a.parent,a.node[ends][band[ends]])
    box=np.s_[8:-8,16:-16,16:-16]
    nd=a.node[box]
    unique=np.unique(nd[nd>=0])
    missing=np.count_nonzero(needed[ends]&~band[ends])
    changed=np.count_nonzero(thin[unique]!=allkey[unique])
    assert missing or not changed
    valid=(nd>=0)&(reference>=2)
    pos=np.flatnonzero(valid)
    features=[pos//(320*320),dry[box][valid]]+[fields[j][box][valid] for j in (0,1,4)]
    orig=Pairs(pos,features,nd[valid],reference[valid]>=3)
    merged=Pairs(pos,features,allkey[nd[valid]],reference[valid]>=3)
    a1,a2=list(orig.metric(analytical))
    b1,b2=list(merged.metric(analytical))
    assert a1['pairs']+a2['pairs']==b1['pairs']+b2['pairs']
    assert a2['pairs']<=b2['pairs'] and b1['pairs']<=a1['pairs']
    extra=b2['pairs']-a2['pairs']
    lost=extra-(b2['tied']-a2['tied'])
    assert 0<=lost<=extra
    return dict(nodes=len(unique),keys=len(np.unique(allkey[unique])),face_missing=missing,
                different=changed,distinct=a1['pairs'],common_node=a2['pairs'],common_key=extra,
                not_tied=lost)


def check():
    """Against brute-force all-pairs widest-path closure on small 3D grids."""
    from scipy.spatial.distance import cdist
    rng=np.random.default_rng(214893)
    checks=0
    for r in range(96):
        h=rng.integers(0,8,size=(5,4,4))
        m=h>0
        t=tree(h)
        zyx=np.argwhere(m)
        ids=t.node[m]
        heights=h[m]
        adj=cdist(zyx,zyx,'cityblock')<=1
        b=np.minimum.outer(heights,heights)*adj
        for k in range(len(ids)):
            b=np.maximum(b,np.minimum.outer(b[:,k],b[k,:]))
        named=first(t.parent,ids[(zyx[:,0]==1)|(zyx[:,0]==3)])
        outer=first(t.parent,ids[zyx[:,0]!=2])
        inside=ids[zyx[:,0]==2]
        assert np.array_equal(named[inside],outer[inside])
        seen=rng.random(len(ids))<(.0,.01,.1,.25)[r%4]
        code=first(t.parent,ids[seen])[ids]
        equal=heights[:,None]==heights
        _,names=np.unique(b[:,seen],axis=0,return_inverse=True)
        assert np.array_equal(equal&(names[:,None]==names),equal&(code[:,None]==code))
        checks+=int(np.triu(equal,1).sum())
    print('First measured ancestor and widest-path identity:',checks,'equal-aperture pairs checked')
