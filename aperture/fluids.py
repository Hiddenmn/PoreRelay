"""Two-fluid readout. Label 1: solid, 2: water, 3: oil."""
from __future__ import annotations
import numpy as np

CELLS=tuple('n'+str(a)+str(b) for a in range(1,4) for b in range(1,4))


def phases(oil,pore):
    """Build a phase volume from oil scores and a pore estimate, without any reference."""
    assert oil.shape==pore.shape
    out=np.ones(oil.shape,dtype='u1')
    out[pore>=.5]=2
    out[oil>=.5]=3
    return out


def counts(labels,oil,pore):
    target=np.asarray(labels)
    assert target.dtype.kind in 'iu' and target.min()>=1 and target.max()<=7
    y=np.minimum(3,target).astype('u1')
    pred=phases(oil,pore)
    assert pred.shape==y.shape
    ix=(y.ravel()-1)*3+pred.ravel()-1
    c=np.bincount(ix,minlength=9)
    outside=(oil>=.5)&(pore<.5)
    assert c.sum()==target.size
    return dict(zip(CELLS,map(int,c),strict=True))|dict(
        wet_outside=int((outside&(target==2)).sum()),oil_outside=int(outside.sum()),
        outside_rock=int((outside&(target==1)).sum()))


def metrics(r):
    m=np.array([int(r[k]) for k in CELLS],dtype='i8').reshape(3,3)
    old=m.sum(1)
    new=m.sum(0)
    assert (m>=0).all() and old[1:].sum()>0 and new[1:].sum()>0
    def iou(hit,u):
        assert 0<=hit<=u
        return 100.*hit/u if u else 100.
    oil=iou(m[2,2],old[2]+new[2]-m[2,2])
    water=iou(m[1,1],old[1]+new[1]-m[1,1])
    wmax=iou(int(m[1,1]+m[1,2])-int(r['wet_outside']),old[1])
    full=iou(m[1:,1:].sum(),m.sum()-m[0,0])
    pore=iou(m[1:,1:].sum()-int(r['oil_outside'])+int(r['outside_rock']),
             m.sum()-m[0,0]-int(r['outside_rock']))
    truth=100.*old[2]/(old[1]+old[2])
    estimate=100.*new[2]/(new[1]+new[2])
    assert water<=wmax+1.e-10
    return dict(oil=oil,water=water,fluid=full,limit=wmax,pore=pore,
                reference=truth,estimate=estimate,bias=estimate-truth,absolute=abs(estimate-truth))


def summary(x):
    import pandas as pd
    rates=pd.DataFrame([metrics(r) for r in x.to_dict('records')])
    index=['gap','target','key','arm','seed']
    assert not x.duplicated(index).any()
    df=pd.concat([x[index].reset_index(drop=True),rates],axis=1)
    assert df.groupby(['gap','key']).reference.nunique().eq(1).all()
    group=df.groupby(['gap','arm','target','seed'])[list(rates)].mean().reset_index()
    avg=group.groupby(['gap','arm','target'])[list(rates)].mean().reset_index()
    assert avg.groupby(['gap','arm']).size().eq(2).all()
    across=avg.groupby(['gap','arm'])[list(rates)].mean().reset_index()
    across['target']='macro'
    return pd.concat([avg,across],ignore_index=True)


def verify():
    rng=np.random.default_rng(836546)
    def score(a,b):
        return 100.*(a&b).sum()/(a|b).sum() if (a|b).any() else 100.
    n=0
    for i in range(150):
        y=rng.integers(1,8,size=(6,11,17))
        yy=(y>=3)
        if i%3==0:y[yy]=3
        if i%7==0:y[y==2]=1
        if i%11==0:y[y==1]=2
        p=rng.random(y.shape)
        d=rng.random(y.shape)
        if i%2==0:p*=d
        if i%5==0:d=np.zeros_like(d)
        if i%13==0:p[::2]=.5
        if i%17==0:d[:,::2]=.5
        r=metrics(counts(y,p,d))
        m=p>=.5
        a=d>=.5
        w=a&~m
        t=100.*(y>=3).sum()/(y>=2).sum()
        e=100.*m.sum()/(m|w).sum()
        vals=dict(oil=score(m,y>=3),water=score(w,y==2),
                  fluid=score(m|w,y>=2),limit=score(a&(y==2),y==2),
                  pore=score(a,y>=2),reference=t,estimate=e,bias=e-t,absolute=abs(e-t))
        assert max(abs(float(r[k])-float(u)) for k,u in vals.items())<1.e-10
        n+=len(vals)
    print(n,'fluid measurements checked by direct set operations')
