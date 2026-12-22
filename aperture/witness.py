"""What would one randomly drawn distinguishing measurement say?

The choice of measuring location uses geometry and observation availability
only. Scores below integrate over the draw, not a vote among observations.
"""
from __future__ import annotations
import numpy as np
from .aliasing import first
from .branch import tree
from .exposure import levels
from .twins import Pairs


def response(t,observed):
    """Height, component ID and fraction of positive bits for each query node."""
    valid=(t.node>=0)&(observed>0)
    node=t.node[valid]
    key=first(t.parent,node)
    seen=np.bincount(node,minlength=len(t)+1)
    pos=np.bincount(t.node[valid&(observed>=3)],minlength=len(t)+1)
    for i,p in enumerate(t.parent):
        if p>=0:
            seen[p]+=seen[i]
            pos[p]+=pos[i]
    assert np.all((key==len(t))==(seen[key]==0))
    h=np.r_[t.level,0]
    frac=pos/np.maximum(seen,1)
    frac[-1]=.5
    return key,h,frac


def build(dry,fields,observed,reference):
    assert fields.shape==(5,48,352,352)
    assert observed.shape==dry.shape==(48,352,352)
    assert not np.any(observed[8:-8]) and reference.shape==(32,320,320)
    t=tree(levels(fields))
    key,h,positive=response(t,observed)
    window=np.s_[8:-8,16:-16,16:-16]
    n=t.node[window]
    ok=(n>=0)&(reference>=2)
    pos=np.flatnonzero(ok)
    f=[pos//(320*320),dry[window][ok]]+[fields[j][window][ok] for j in (0,1,4)]
    site=key[n[ok]]
    pairs=Pairs(pos,f,site,reference[ok]>=3)
    ix=key[n.ravel()[pairs.flat]]
    return pairs,h[ix],positive[ix]


def one(pairs,height,positive):
    """Expected credit in every local stratum, using grouped prefix counts."""
    oil=pairs.oil.astype('i8')
    g=pairs.feature
    cell=pairs.cell
    assert len(g)==len(height)==len(positive) and np.all((positive>=0)&(positive<=1))
    assert np.all(np.diff(g)>=0) and np.all(np.diff(cell)>=0)
    order=np.lexsort((height,g))
    a,b=g[order],height[order]
    start=np.flatnonzero(np.r_[True,(a[1:]!=a[:-1])|(b[1:]!=b[:-1])])
    block=np.cumsum(np.isin(np.arange(len(g)),start))-1
    reset=np.flatnonzero(np.r_[True,a[start][1:]!=a[start][:-1]])
    z=np.zeros(len(g),'f8')
    n=np.zeros(len(g),'i8')
    for c,prob in [(1-oil,positive),(oil,1-positive)]:
        # For each site obtain counts of the opposite class at all lower
        # heights and at the same height but in other separators.
        at=np.add.reduceat(c[order],start)
        before=np.cumsum(at)-at
        lower=(before[block]-before[reset][a])
        within=np.bincount(cell,weights=c,minlength=cell[-1]+1).astype('i8')[cell[order]]
        tie=at[block]-within
        assert (tie>=0).all() and (lower>=0).all()
        use=(c[order]==0)
        n+=use*(2*lower+tie)
        z+=use*prob[order]*(lower+0.5*tie)
    total=np.bincount(a,weights=n).astype('i8')
    assert np.array_equal(total,2*pairs.n[0])
    credit=np.bincount(a,weights=z)
    assert np.all(credit>=0) and np.all(credit<=pairs.n[0]+1e-7)
    return credit


def metric(pairs,height,positive):
    correct=one(pairs,height,positive)
    for name,n,v in zip(('distinct','same'),pairs.n,(correct,.5*pairs.n[1]),strict=True):
        m=n>0
        yield dict(group=name,strata=int(m.sum()),pairs=int(n.sum()),
                   credit=float(v.sum()),by_stratum=100*float((v[m]/n[m]).mean()) if m.any() else None)


def summary(x):
    import pandas as pd
    key=['layer','group','seed','target','key']
    assert not x.duplicated(key).any()
    assert ((x.pairs==0)==x.by_stratum.isna()).all()
    y=x.assign(pair=100*x.credit/x.pairs.mask(x.pairs==0))
    cols=['pair','by_stratum']
    a=y.groupby(key[:-1])[cols].mean()
    left=a.xs('BC',level='target')
    right=a.xs('WF',level='target')
    assert left.index.equals(right.index)
    total=(left+right)*.5
    b=a.groupby(level=['layer','group','target']).mean().reset_index()
    m=total.groupby(level=['layer','group']).mean().reset_index().assign(target='macro')
    return pd.concat([b,m],ignore_index=True)


def check():
    """Brute force over all possible query pairs and witness labels on small grids."""
    from scipy.spatial.distance import cdist
    rng=np.random.default_rng(1447)
    examples=distinct=equal=detached=0
    for r in range(125):
        h=rng.integers(0,5,size=(5,5,5))
        t=tree(h)
        zyx=np.argwhere(h>0)
        ids=t.node[h>0]
        weights=h[h>0]
        b=np.minimum.outer(weights,weights)*(cdist(zyx,zyx,'cityblock')<=1)
        for i in range(len(ids)):
            b=np.maximum(b,np.minimum.outer(b[:,i],b[i,:]))
        obs=np.zeros_like(h)
        obs[::4]=rng.integers(1,8,size=(2,5,5))
        obs[rng.random(h.shape)<(0,.7,.95,1)[r%4]]=0
        key,height,prob=response(t,obs)
        seen=obs[h>0]>0
        bits=obs[h>0][seen]>=3
        values=rng.integers(0,2,size=len(ids))
        flat=np.flatnonzero(zyx[:,0]==2)
        p=Pairs(flat,[weights[flat]],key[ids[flat]],values[flat].astype(bool))
        actual=one(p,height[key[ids[p.flat]]],prob[key[ids[p.flat]]])
        expected=np.zeros_like(actual)
        for u,i in enumerate(p.flat):
            high=b[i,seen].max(initial=0)
            assert height[key[ids[i]]]==high
            if high==0:detached+=1
            if not values[i]:continue
            for v,j in enumerate(p.flat):
                if values[j] or weights[i]!=weights[j]:continue
                examples+=1
                a1,a2=b[i,seen],b[j,seen]
                if np.array_equal(a1,a2):
                    assert key[ids[i]]==key[ids[j]]
                    equal+=1
                    continue
                distinct+=1
                assert key[ids[i]]!=key[ids[j]]
                m=max(a1.max(),a2.max())
                wins=[]
                for ai,aj,tag in [(a1,a2,True),(a2,a1,False)]:
                    if ai.max()!=m:continue
                    candidates=ai==m
                    assert np.all(aj[candidates]<ai[candidates])
                    wins.append((bits[candidates]==tag).mean())
                expected[p.feature[u]]+=np.mean(wins)
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)
    assert min(equal,distinct,detached)>0
    print('One-label choices:',examples,'pairs,',distinct,'distinguishable,',
          equal,'equal and',detached,'disconnected sites')
