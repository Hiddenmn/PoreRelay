"""Operational checks of a final reconstruction; no use of the reference for triage.

For every mixture that chooses one member's value separately at each voxel,
the intersection and union supply sharp lower and upper connectivity sets.
These are sensitivity bounds on the predictions, not coverage intervals for truth."""
from __future__ import annotations
import numpy as np
from .measure import connections, patches
from .packets import check
from .portgraph import PortGraph, levels


def count(m):
    return int(np.count_nonzero(m))


def same_budget(loss,score,k):
    """Valid even at a tied cutoff: expected loss under uniform choice among ties."""
    assert loss.shape==score.shape
    if not k:
        return 0.
    u=score.ravel()
    x=np.partition(u,len(u)-k)[len(u)-k]
    larger=score>x
    tie=score==x
    return float(loss[larger].sum()+(k-count(larger))*loss[tie].mean())


def bounds(masks,lo,hi,minimum=4):
    assert len(masks)>0
    a,b=patches(lo,minimum),patches(hi,minimum)
    def reach(m):
        return connections(lo,m,hi,a,b)
    avg=np.mean(masks,axis=0,dtype='f4')
    bottom=avg==1.
    top=avg>0.
    table=np.stack([reach(m) for m in masks])
    lower,upper=reach(bottom),reach(top)
    check(not (lower&~table.all(0)).any() and not (table.any(0)&~upper).any(),'Port monotonicity')
    return bottom,top,lower,upper,table


def column_totals(field,size=64):
    z,y,x=field.shape
    assert y%size==0 and x%size==0
    return field.reshape(z,y//size,size,x//size,size).sum((0,2,4),dtype='f8')


def review(prob,dry,truth,raw=None,size=64,k=5,threshold=.5):
    """Compare same-cost review policies on a fixed grid of through-depth columns."""
    assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    p=prob.mean(0)
    m=p>=threshold
    choices=prob>=threshold
    g=(choices.any(0)^choices.all(0))
    error=truth^m
    scores={'predicted':m,'dry':dry,'probability':p,'soft':p*(1.-p),'disagree':g,'var':prob.var(0)}
    if raw is not None:
        scores.update(raw)
    pooled={a:column_totals(b,size) for a,b in scores.items()}
    target=column_totals(error,size)
    return dict(errors=count(error),cols=target.size,k=k,random=count(error)*k/target.size,
                oracle=same_budget(target,target,k),
                **{a:same_budget(target,v,k) for a,v in pooled.items()})


def assess(prob,lo,hi,truth,minimum=4,threshold=.5,transport=False):
    prob=np.asarray(prob,dtype=np.float32)
    check(prob.ndim==4 and tuple(prob.shape[1:])==tuple(truth.shape),'Expected aligned ensemble fields.')
    bottom,top,lower,upper,table=bounds(prob>=threshold,lo,hi,minimum)
    vote=table.mean(0)
    p=prob.mean(0)
    mean=p>=threshold
    graph=PortGraph(lo,hi,len(truth),minimum)
    def reach(m):
        return connections(lo,m,hi,*graph.ab)
    forecast=reach(mean)
    check(not (lower&~forecast).any() and not (forecast&~upper).any(),'Mean outside interval')
    flip=upper&~lower
    uncertain=(vote>0.)&(vote<1.)
    fixed=~uncertain
    a=levels(p,graph.contacts(p))
    check(np.isfinite(a).all(),'Every face pair has a finite margin on a full score grid')
    check(np.array_equal(forecast,a>=threshold),'Level sweep')
    # Every gate above is computed from forecasts and fixed visible faces.
    real=reach(truth)
    mistakes=forecast^real
    high_cost=total=count(flip)
    shared=reach(truth&mean)
    upper_error=reach(truth|mean)
    k=count(uncertain)
    out=dict(n=len(prob),pairs=real.size,true=count(real),pred=count(forecast),found=count(forecast&real),
             false=count(forecast&~real),missed=count(real&~forecast),err=count(mistakes),
             same_path=count(shared),union_leak=count(upper_error&~real),
             positive=count(lower),bad_positive=count(lower&~real),negative=count(~upper),
             bad_negative=count(~upper&real),ambiguous=total,amb_error=count(flip&mistakes),
             amb_true=count(flip&real),amb_forecast=count(flip&forecast),vote_flags=k,
             vote_error=count(uncertain&mistakes),unanimous_but_flagged=count(flip&fixed),
             stable_missed_extra=count(flip&fixed&mistakes),
             margin=same_budget(mistakes,-np.abs(a-threshold),high_cost),
             uniform=count(mistakes)*total/max(1,real.size),
             threshold_gap=count(top^bottom),threshold_error=count((top^bottom)&(truth^mean)),
             voxel_errors=count(truth^mean))
    if transport:
        from .transport import conductance
        for name,mask in [('min',bottom),('avg',mean),('max',top),('actual',truth)]:
            out[name]=conductance(mask,lo,hi)['effective_pct']
        check(out['min']<=out['avg']+1.e-6 and out['avg']<=out['max']+1.e-6,'Rayleigh monotonicity')
    return out
