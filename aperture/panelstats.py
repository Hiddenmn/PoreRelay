"""Paired comparisons across stochastic fits for fixed evaluation volumes.

The performance array is first averaged over depths within the target,
then over the two targets. No test of a population of rocks is performed."""
from __future__ import annotations
from math import comb
from collections import defaultdict
import numpy as np
from .packets import read, check, ROOT


DESIGN=read(ROOT/'protocols/study.json')


SEEDS=tuple(DESIGN['seeds'])


def signs(a):
    a=np.asarray(a,dtype='f8')
    assert a.shape==(12,) and np.isfinite(a).all()
    p=int((a>0.).sum())
    n=int((a<0.).sum())
    k=p+n
    prob=min(1.,2.*sum(comb(k,i) for i in range(min(p,n)+1))/2**k)
    x=np.sort(a)
    return dict(n=len(a),wins=p,ties=len(a)-k,losses=n,change=a.mean(),sd=a.std(ddof=1),
                median=np.median(a),lo=x[2],hi=x[-3],minimum=x[0],maximum=x[-1],p=prob)


def holm(p):
    p=np.asarray(p,dtype='f8')
    check(p.ndim==1 and len(p)>0 and ((p>=0.)&(p<=1.)).all(),'Invalid p-values')
    order=np.argsort(p,kind='stable')
    adjusted=np.empty(len(p))
    adjusted[order]=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adjusted


def aggregate(rows,field='oil',repeats=SEEDS,depths=None):
    """Single condition and single gap. Arm with seed 0 is deterministic."""
    groups=defaultdict(dict)
    depths={'BC':2,'WF':4} if depths is None else depths
    for r in rows:
        a,s,t,d=r['arm'],int(r['seed']),r['target'],r['key']
        k=(a,s,t)
        check(t in depths and d not in groups[k] and (s==0 or s in repeats),'Invalid group')
        value=r[field]
        groups[k][d]=float(value) if value not in ('',None,'NA') else None
    roster={t:sorted({d for (arm,s,t0),g in groups.items() if t==t0 for d in g}) for t in depths}
    check(all(len(roster[t])==n for t,n in depths.items()),'Wrong number of positions')
    def average(x):
        y=[v for v in x if v is not None]
        return np.mean(y) if y else np.nan
    by_arm={}
    for arm in sorted({k[0] for k in groups}):
        used={s for a,s,t in groups if a==arm}
        check(used in ({0},set(repeats)),'Incomplete predictions: '+arm)
        mat={}
        for t in depths:
            v=[]
            for s in ([0] if used=={0} else repeats):
                group=groups[arm,s,t]
                check(sorted(group)==roster[t],'Missing position')
                v.append(average(group.values()))
            mat[t]=np.asarray(v,dtype='f8')
        # A missing conditional endpoint is not silently replaced by the other core.
        mat['macro']=np.mean([mat[t] for t in depths],axis=0)
        by_arm[arm]=mat
    return by_arm


def paired(rows,main,controls):
    check(len(controls)==6 and len(set(controls.values()))==6,'Expected six different planned controls')
    results=aggregate(rows)
    m=results[main]
    check(len(m['macro'])==len(SEEDS),'Must be fit-level performance')
    out=[]
    for contrast,arm in controls.items():
        q=results[arm]
        d=m['macro']-q['macro']
        out.append(dict(contrast=contrast,control=arm,main_mean=m['macro'].mean(),control_mean=q['macro'].mean(),
                        bc_delta=(m['BC']-q['BC']).mean(),wf_delta=(m['WF']-q['WF']).mean(),**signs(d)))
    for row,p in zip(out,holm([v['p'] for v in out])):
        row['holm']=p
    return out
