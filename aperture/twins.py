"""Pairwise oil/water discrimination conditional on matched node descriptors.

Only the reference stratification uses fluid identity. No training or output
modification. Values credited as 0, 1 or 2 half-wins are integer exact.
"""
from __future__ import annotations
import numpy as np


def count(starts,oil):
    n=len(oil)
    begin=np.flatnonzero(starts)
    pos=np.add.reduceat(oil.astype('i8'),begin)
    return pos*(np.diff(np.r_[begin,n])-pos)


def less(groups,oil,p):
    """Mann-Whitney counts within each integer group, with half credit for ties."""
    idx=np.lexsort((p,groups))
    v=p[idx]
    tag=groups[idx]
    begin=np.flatnonzero(np.r_[True,(tag[1:]!=tag[:-1])|(v[1:]!=v[:-1])])
    good=np.add.reduceat(oil[idx].astype('i8'),begin)
    other=np.diff(np.r_[begin,len(oil)])-good
    number=tag[begin]
    reset=np.flatnonzero(np.r_[True,number[1:]!=number[:-1]])
    assert np.array_equal(number[reset],np.arange(len(reset)))
    through=np.cumsum(other)
    before=(through[reset]-other[reset])[number]
    wins=good*(through-before-other)
    ties=good*other
    return np.add.reduceat(wins,reset),np.add.reduceat(ties,reset)


class Pairs:
    """Pre-sort by exact descriptors and then by aperture-tree node."""
    def __init__(self,flat,features,nodes,oil):
        if not (len(flat)==len(nodes)==len(oil)>0 and np.all(nodes>=0)):
            raise ValueError('No candidate sites')
        order=np.lexsort([nodes,*features])
        start=np.zeros(len(order),bool)
        start[0]=True
        for a in features:
            start[1:]|=a[order[1:]]!=a[order[:-1]]
        s=start.copy()
        s[1:]|=nodes[order[1:]]!=nodes[order[:-1]]
        self.flat=flat[order]
        self.oil=oil[order]
        self.feature=np.cumsum(start,dtype='i8')-1
        self.cell=np.cumsum(s,dtype='i8')-1
        self.first=self.cell[start]
        size_all=count(start,self.oil)
        together=np.add.reduceat(count(s,self.oil),self.first)
        self.n=(size_all-together,together)
        assert all((v>=0).all() for v in self.n)

    def metric(self,score):
        p=np.ravel(score)[self.flat]
        if not np.all(np.isfinite(p)):raise ValueError('Invalid score')
        raw=less(self.feature,self.oil,p)
        same=[np.add.reduceat(v,self.first) for v in less(self.cell,self.oil,p)]
        diff=[a-b for a,b in zip(raw,same)]
        for label,npair,(wins,ties) in zip(('distinct','same'),self.n,(diff,same),strict=True):
            assert (wins>=0).all() and (ties>=0).all() and (npair>=wins+ties).all()
            use=npair>0
            ok=2*wins+ties
            n=int(npair.sum())
            yield dict(group=label,sites=len(self.oil),pairs=n,strata=int(use.sum()),
                       largest=int(npair.max()),higher=int(wins.sum()),tied=int(ties.sum()),
                       lower=n-int(wins.sum()+ties.sum()),
                       by_stratum=50.*float((ok[use]/npair[use]).mean()) if n else None)


def select(dry,fields,labels):
    """Use the full inference tree, also where the margin contains a wider path."""
    from .branch import tree
    from .exposure import levels
    if not (dry.shape==(48,352,352) and fields.shape==(5,48,352,352)
            and labels.shape==(32,320,320)):
        raise ValueError('Unexpected inference grid')
    inner=np.s_[8:-8,16:-16,16:-16]
    n=tree(levels(fields)).node[inner]
    ok=(n>=0)&(labels>=2)
    pos=np.flatnonzero(ok)
    plane=pos//(320*320)
    values=[plane,dry[inner][ok]]+[fields[i][inner][ok] for i in (0,1,4)]
    matched=Pairs(pos,values,n[ok],labels[ok]>=3)
    # The metric omits strata with no eligible pairs from the unweighted mean.
    return matched


def summary(x):
    """Average first over depths of one rock, then over rocks and fits."""
    import pandas as pd
    keys=['layer','group','seed','target','key']
    assert not x.duplicated(keys).any()
    assert (x.higher+x.lower+x.tied==x.pairs).all()
    assert (x[['higher','lower','tied','pairs','strata']]>=0).all(axis=None)
    assert ((x.pairs==0)==x.by_stratum.isna()).all()
    x=x.copy()
    d=x.pairs.mask(x.pairs==0,np.nan)
    x['pair']=50.*(2*x.higher+x.tied)/d
    x['ties']=100.*x.tied/d
    v=['pair','ties','by_stratum']
    m=x.groupby(keys[:-1],as_index=False)[v].mean()
    a=m.set_index(keys[:-1])
    left=a.xs('BC',level='target')
    right=a.xs('WF',level='target')
    assert left.index.equals(right.index)
    u=((left+right)/2).reset_index().assign(target='macro')
    pred=pd.concat([m,u],ignore_index=True).groupby(['layer','group','target'])[v]
    return pd.concat([pred.mean(),pred.std().add_suffix('_sd'),pred.count().add_suffix('_n')],axis=1).reset_index()


def check():
    """Enumerate pairs on random small fields. Vary ties and empty categories."""
    rng=np.random.default_rng(3859289)
    total=0
    for m in range(170):
        n=3+m%61
        s=rng.integers(0,1+m%5,n)
        f=rng.integers(0,1+m%4,n)
        x=rng.integers(0,1+m%8,n)
        label=rng.integers(0,2,n).astype(bool)
        if m%9==0:label[:]=m%2
        idx=rng.permutation(n)
        a=Pairs(idx,[s,f],x,label)
        p=rng.integers(0,1+m%11,n)
        for report in a.metric(p):
            near=report['group']=='same'
            wins=ties=pairs=0;groups={}
            for i in np.flatnonzero(label):
                for j in np.flatnonzero(~label):
                    if s[i]!=s[j] or f[i]!=f[j] or (x[i]==x[j])!=near:continue
                    tie=p[idx[i]]==p[idx[j]]
                    win=p[idx[i]]>p[idx[j]]
                    wins+=int(win);ties+=int(tie);pairs+=1
                    groups.setdefault((s[i],f[i]),[]).append(100.*win+50.*tie)
            assert (wins,ties,pairs,len(groups))==tuple(report[k] for k in ('higher','tied','pairs','strata'))
            if groups:
                assert np.isclose(np.mean([np.mean(v) for v in groups.values()]),report['by_stratum'])
            else:
                assert report['by_stratum'] is None
            total+=pairs
    print('Matched oil-water choices: 170 enumerations,',total,'pairs')
