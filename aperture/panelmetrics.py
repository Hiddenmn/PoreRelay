"""Single-reconstruction metrics in the 320-pixel central field."""
from __future__ import annotations
import numpy as np
from .packets import check
from .d8physical import budget, by_mass, vox
from .measure import patches, connections
from .d8reach import anchor_groups, group_scores
from .morphology import area as edges, sizes, lump, routewise
from .airdevelop import precision_curve


from .cohort import ZONE
def ratio(n,d):
    return 100.*float(n)/float(d) if d else None


def jaccard(a,b):
    hit=np.count_nonzero(a&b)
    union=np.count_nonzero(a|b)
    return ratio(hit,union) if union else 100.


def stepcurve(y,p):
    if not y.any():
        return None
    return precision_curve(y,p)[0]


def layers(y,m):
    union=(y|m).sum((1,2))
    same=(y&m).sum((1,2))
    r=y.sum((1,2))
    p=m.sum((1,2))
    return dict(true=r.tolist(),positive=p.tolist(),hit=same.tolist(),union=union.tolist())


def base(y,p,*,mask=None,rules=False):
    m=p>=.5 if mask is None else mask
    assert m.dtype==bool and m.shape==y.shape and y.dtype==bool
    lp=layers(y,m)
    n,t,s,u=map(sum,(lp['true'],lp['positive'],lp['hit'],lp['union']))
    start=len(y)//2-4
    d=np.asarray(lp['true'])-np.asarray(lp['positive'])
    result=dict(oil=ratio(s,u) if u else 100.,centre=jaccard(y[start:start+8],m[start:start+8]),
                precision=ratio(s,t),recall=ratio(s,n),dice=ratio(2*s,n+t),
                true=n,positive=t,hit=s,union=u,fn=n-s,fp=t-s,
                fraction=ratio(n,y.size),predicted_fraction=ratio(t,y.size),
                absolute=ratio(abs(n-t),y.size),layer=ratio(np.abs(d).sum(),y.size))
    if not rules:
        result.update(ap=stepcurve(y,p),brier100=100.*np.mean((p-y)**2,dtype='f8'))
    return result,lp


def structure(q,m):
    b,s=sizes(m)
    result=lump(q.labels,q.sizes,m,code=(b,s))
    result.update(routewise(q.labels,b))
    result.update(group_scores(q.labels,q.groups,m))
    result.update(surface_true=q.faces,surface_pred=edges(m))
    result.update(surface_error=ratio(abs(q.faces-result['surface_pred']),q.faces))
    f=q.connections(m)
    common=q.connections(m&q.y)
    check(not (common&~(q.real&f)).any(),'Common-path consistency')
    result.update(pairs=q.real.size,real=int(q.real.sum()),forecast=int(f.sum()),linked=int((f&q.real).sum()),
                  missed=int((q.real&~f).sum()),spurious=int((f&~q.real).sum()),shared=int(common.sum()),
                  link_f=ratio(2*(f&q.real).sum(),f.sum()+q.real.sum()),
                  shared_f=ratio(2*common.sum(),f.sum()+q.real.sum()))
    return result


class Case:
    def __init__(self,obs,labels,legacy):
        self.g=obs.gap
        self.y=labels>=3
        self.water=labels==2
        self.legacy=legacy
        self.dry=vox(obs.cut(obs.dry))[ZONE]
        self.lo=vox(obs.low)[-1][ZONE[1:]]>=3
        self.hi=vox(obs.high)[0][ZONE[1:]]>=3
        check(self.y.shape==(self.g,)+self.lo.shape and self.y.shape==legacy.shape==self.dry.shape,'Spatial layout')
        self.count=budget(obs)
        self.ua=patches(self.lo)
        self.ub=patches(self.hi)
        self.real=self.connections(self.y)
        self.labels,self.groups=anchor_groups(self.y,self.lo,self.hi)
        self.sizes=np.bincount(self.labels.ravel())
        self.faces=edges(self.y)
        self.support=self.y|self.water

    def connections(self,m):
        return connections(self.lo,m,self.hi,self.ua,self.ub)

    def summary(self):
        return dict(oil=int(self.y.sum()),water=int(self.water.sum()),n=self.y.size,
                    dry=float(self.dry.sum(dtype='f8')),oil_pct=100*self.y.mean(),
                    oil_in_fluid=ratio(self.y.sum(),self.support.sum()),nr=len(self.sizes)-1,
                    labels_same=jaccard(self.y,self.legacy),geometry=jaccard(self.support,self.dry>=.5),
                    dry_cover=ratio((self.y&(self.dry>=.5)).sum(),self.y.sum()),counts=self.count,
                    first=len(self.ua),last=len(self.ub),links=int(self.real.sum()),
                    **group_scores(self.labels,self.groups,self.y))

    def evaluate(self,maps,job,free):
        p=maps['oil']
        m=p>=.5
        report,ly=base(self.y,p)
        report.update(other=jaccard(self.legacy,m),
                      outside=ratio(np.count_nonzero(m&~self.support),report['positive']),
                      outside_dry=ratio(np.count_nonzero(m&(self.dry<.5)),report['positive']))
        if 'pore' in maps:
            report.update(pore=jaccard(self.support,maps['pore']>=.5))
        if 'proposal' in maps:
            z=maps['proposal']
            report.update(proposal=jaccard(self.y,z>=.5))
        # Limited-band arms must not be given a quota inferred from hidden bands.
        if not free and not job['arm'].startswith('span.') and job['trial'] in ('primary','own'):
            fixed=by_mass(p,self.count)
            report.update(quota=jaccard(self.y,fixed))
        if job['trial'] in ('primary','own'):
            report.update(structure(self,m))
        return report,ly
