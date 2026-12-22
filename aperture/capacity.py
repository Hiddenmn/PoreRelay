"""Exact, label-informed IoU ceilings under three representations of a dry pore site."""
from __future__ import annotations
import numpy as np
from .aliasing import first
from .branch import tree
from .exposure import levels

NAMES=('local','ancestor','node')


def prefix(pos,neg,all_oil,outside):
    """Max over unrestricted cell-constant rules. Outside dry pores: oracle or strict."""
    assert np.all((pos>=0)&(neg>=0)&((pos+neg)>0)) and pos.sum()+outside==all_oil
    if all_oil==0:return 100.,100.
    order=np.argsort(-pos/(pos+neg),kind='stable')
    p=np.r_[0,np.cumsum(pos[order],dtype='i8')]
    d=all_oil+np.r_[0,np.cumsum(neg[order],dtype='i8')]
    return float(np.max(100.*(p+outside)/d)),float(np.max(100.*p/d))


def cells(classes,oil,all_oil,control=None):
    order=np.lexsort(classes)
    start=np.zeros(len(oil),bool)
    start[0]=True
    for c in classes:
        v=c[order]
        start[1:]|=v[1:]!=v[:-1]
    begin=np.flatnonzero(start)
    size=np.diff(np.r_[begin,len(start)])
    hit=np.add.reduceat(oil[order].astype('i8'),begin)
    miss=size-hit
    out=all_oil-int(hit.sum())
    assert out>=0 and miss.min()>=0
    best,hard=prefix(hit,miss,all_oil,out)
    conflict=(hit>0)&(miss>0)
    violations=None
    if control is not None:
        p=control[order]>=.5
        violations=int(np.sum((p[1:]!=p[:-1])&~start[1:]))
    return dict(cells=len(begin),solo=int((size==1).sum()),mixed=int(conflict.sum()),
                mixed_oil=int(hit[conflict].sum()),miss=int(np.minimum(hit,miss).sum()),
                optimal=best,hard=hard,violations=violations)


def quantify(dry,f,seen,ref,baseline):
    """Each upper envelope uses all 32 hidden planes at once, never an average over slices."""
    assert len(seen)==len(dry)==48 and len(ref)==32 and not seen[8:-8].any()
    t=tree(levels(f))
    valid=t.node>=0
    tag=first(t.parent,t.node[valid&(seen>0)])
    box=np.s_[8:-8,16:-16,16:-16]
    live=valid[box]
    xy=t.node[box][live]
    which=np.flatnonzero(live)
    sites=[which//(320*320),dry[box][live],*[f[c][box][live] for c in (0,1,4)]]
    oil=ref>=3
    all_oil=int(oil.sum())
    assert all_oil and np.array_equal(dry[box]>=.5,live)
    base=dict(dry=int(live.sum()),oil=all_oil,outside=int(oil[~live].sum()))
    out=[]
    for key,added in zip(NAMES,([], [tag[xy]], [xy]),strict=True):
        a=baseline.get(key)
        stat=cells(sites+added,oil[live],all_oil,None if a is None else a[live])
        r=dict(partition=key,**base,**stat)
        if a is not None:
            mask=a>=.5
            r['actual']=100.*np.count_nonzero(mask&oil)/np.count_nonzero(mask|oil)
            assert r['actual']<=r['optimal']+1.e-8 or r['violations']>0
        else:
            r['actual']=None
        out.append(r)
    for a,b in zip(out,out[1:]):
        assert a['cells']<=b['cells'] and a['mixed_oil']>=b['mixed_oil'] and a['miss']>=b['miss']
        assert a['optimal']<=b['optimal']+1.e-9 and a['hard']<=b['hard']+1.e-9
    return out


def brute():
    rng=np.random.default_rng(92758)
    nt=0
    for n in range(1,12):
        take=np.arange(1<<n)[:,None]>>np.arange(n)&1
        for _ in range(24):
            pos,neg=rng.integers(0,30,size=(2,n))
            neg[pos+neg==0]=1
            ext=int(rng.integers(0,21))
            total=int(pos.sum()+ext)
            if total==0:continue
            hit=take@pos
            union=take@neg+total
            ref=(np.max(100.*(ext+hit)/union),np.max(100.*hit/union))
            assert np.allclose(prefix(pos,neg,total,ext),ref,rtol=0,atol=2.e-12)
            nt+=len(take)
    assert prefix(np.zeros(2),np.ones(2),0,0)==(100.,100.)
    print('Exhaustive cell labellings verified:',nt)


def summary(x):
    import pandas as pd
    assert not x.duplicated(['key','partition']).any() and set(x.partition)==set(NAMES)
    assert (x.dry>=x.cells).all() and (x.hard<=x.optimal+1.e-8).all()
    assert x.optimal.between(0,100).all()
    a=x.assign(oil_mixed=100.*x.mixed_oil/x.oil,errors=100.*x.miss/x.oil,
               singleton=100.*x.solo/x.dry,off=100.*x.outside/x.oil)
    cols=['oil_mixed','errors','singleton','hard','optimal','off']
    mean=a.groupby(['partition','target'])[cols].mean().reset_index()
    equal=mean.groupby('partition')[cols].mean().reset_index().assign(target='macro')
    return pd.concat([mean,equal],ignore_index=True)
