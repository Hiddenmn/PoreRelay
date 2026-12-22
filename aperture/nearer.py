"""Compare the same central planes at two distances from equal-sized observed bands.

Access is measured on one fixed (long) dry field, not by taking a
difference of widest paths in two different cropped volumes.
"""
from __future__ import annotations
import numpy as np


def normal(heights,faces,cut):
    """Return the apertures of the best path to every face in integer thirds."""
    from .branch import tree
    from .exposure import ratio
    assert heights.min()>=0 and heights.max()<=54
    tag=np.full(heights.shape,-1,'i1')
    for k,z in enumerate(faces):
        tag[z]=k
    ratios=ratio(tree(heights),tag,len(faces))
    h=heights[cut]
    r=np.array([v[cut] for v in ratios])
    unrounded=r*h
    a=np.rint(unrounded).astype('i2')
    assert np.max(np.abs(a-unrounded))<1.e-4 and (a<=h).all() and (a>=0).all()
    return h,a


def components(h,t,l0,r0,l1,r1,x,ell=100.,gamma=2.):
    """t=4 arrays of accessible heights, far left/right, near left/right."""
    from .supportlaw import limits
    assert l0<=l1<=x.min() and x.max()<=r1<=r0
    assert t.shape==(4,*h.shape)
    assert (t[2:]>=t[:2]).all() and (t>=0).all() and (t<=h).all()
    r=t/np.maximum(h,1).astype('f8')
    def g(l,u,a,b):
        return limits(a,b,x-l,u-l,gamma,ell)[1]
    old=g(l0,r0,*r[:2])
    mid=g(l1,r1,*r[:2])
    new=g(l1,r1,*r[2:])
    assert np.min(mid-old)>-1.e-10 and np.min(new-mid)>-1.e-10
    return old,mid,new


class Pairs:
    """Match on plane, h, left/right access *before* moving, and binary phase."""
    def __init__(self,h,t,y):
        assert y.shape==h.shape and y.dtype==bool
        old=t[:2].max(0)
        new=t[2:].max(0)
        assert np.all((new>=old)&(new<=h))
        self.pos=np.flatnonzero(old<h)
        z=self.pos//int(np.prod(h.shape[1:]))
        keys=z.copy()
        for r in (h,t[0],t[1]):
            keys=55*keys+r.ravel()[self.pos]
        keys=2*keys+y.ravel()[self.pos]
        different,grp=np.unique(keys,return_inverse=True)
        visible=(new==h).ravel()[self.pos]
        self.label=visible.astype('i1')
        self.group=2*grp+self.label
        self.size=2*len(different)
        self.count=self.hist(None)
        assert self.count.sum()==len(self.pos)
        w=self.count.min(1)
        self.mass=int(w.sum())
        self.info=dict(restricted=int(self.count.sum()),still=int(self.count[:,0].sum()),
                       opened=int(self.count[:,1].sum()),strata=int((w>0).sum()),mass=self.mass,
                       oil_mass=int(w[different%2==1].sum()),dry=int((h>0).sum()))
        self.truth=y
        self.weights=w[:,None]/np.maximum(self.count,1)
        assert np.allclose((self.weights*self.count).sum(0),self.mass)

    def hist(self,u):
        return np.bincount(self.group,weights=u,minlength=self.size).reshape(-1,2)

    def score(self,far,near):
        y=self.truth
        assert y.shape==far.shape==near.shape
        a=far>=.5
        b=near>=.5
        out={}
        for k,m in [('far',a),('near',b)]:
            tp=int(np.count_nonzero(y&m))
            u=int(np.count_nonzero(y|m))
            out.update({k+'_tp':tp,k+'_union':u,k+'_iou':100.*tp/u if u else 100.})
        out['gain']=out['near_iou']-out['far_iou']
        yf=y.ravel()[self.pos]
        for name,prob in [('far',far),('near',near)]:
            s=prob.ravel()[self.pos].astype('f8')
            for field,value in [('error',(s>=.5)!=yf),('brier',(s-yf)**2)]:
                totals=(self.hist(value)*self.weights).sum(0)
                for k,u in zip(('still','opened'),totals,strict=True):
                    out[name+'_'+field+'_'+k]=100.*u/self.mass if self.mass else None
        for field in ('error','brier'):
            for k in ('still','opened'):
                tag=field+'_'+k
                out[tag]=out['far_'+tag]-out['near_'+tag] if self.mass else None
        return out


def align(fields,truth):
    from .exposure import levels
    a=levels(fields)
    assert a.shape==(48,352,352)
    cut=np.s_[16:32,16:336,16:336]
    faces=(7,40,15,32)
    h,t=normal(a,faces,cut)
    assert truth.shape==h.shape==(16,320,320)
    old,mid,new=components(h,t,*faces,np.arange(16,32)[:,None,None])
    pair=Pairs(h,t,truth)
    def fraction(v):
        return 100.*v[h>0].mean()
    info=pair.info|dict(bound_far=fraction(old),distance=fraction(mid-old),
                        geometry=fraction(new-mid),bound_near=fraction(new))
    assert abs(info['bound_far']+info['distance']+info['geometry']-info['bound_near'])<1.e-9
    return pair,info


def summary(x):
    import pandas as pd
    names=['far_iou','near_iou','gain','error_still','error_opened','brier_still','brier_opened',
           'bound_far','distance','geometry','bound_near']
    assert not x.duplicated(['arm','key','seed']).any()
    out=[]
    for arm,part in x.groupby('arm',sort=False):
        assert part.groupby('seed').size().eq(x.key.nunique()).all()
        cells=part.groupby(['seed','target'])[names].mean()
        assert len(cells)==2*part.seed.nunique()
        for title in ('BC','WF','macro'):
            sel=part if title=='macro' else part.loc[part.target==title]
            unit=sel.drop_duplicates('key')
            values=cells.groupby('seed').mean() if title=='macro' else cells.xs(title,level='target')
            agg=values.mean().to_dict()
            if not unit.mass.gt(0).all():
                for k in names:
                    if k.startswith(('error_','brier_')):
                        agg[k]=np.nan
            out.append(dict(target=title,arm=arm,mass=int(unit.mass.sum()),
                            newly=int(unit.opened.sum()),dry=int(unit.dry.sum()),
                            strata=int(unit.strata.sum()),wins=int((values.gain>0).sum()),
                            fits=len(values),**agg))
    return pd.DataFrame(out)


def verify():
    from scipy.ndimage import label
    rng=np.random.default_rng(970301)
    n=m=mass=0
    for i in range(42):
        w=np.array([8,9,13])
        v=rng.integers(0,6,size=w,dtype='i2')
        if i==0:v[:]=0
        if i==1:v[:]=4
        v[rng.random(w)<.32]=0
        faces=(0,7,2,5)
        h,t=normal(v,faces,np.s_[3:5,:,:])
        ref=np.zeros_like(t)
        for j in range(1,6):
            cc,_=label(v>=j)
            for k,z in enumerate(faces):
                mark=np.unique(cc[z])
                use=np.isin(cc[3:5],mark[mark!=0])
                ref[k][use]=j
        assert np.array_equal(ref,t)
        n+=t.size
        y=rng.random(h.shape)<.4
        for g in (0.,2.,4.5):
            for ell in (.2,19.,100.,1.e6):
                a,b,c=components(h,t,*faces,np.array([3.,4.])[:,None,None],ell,g)
                m+=a.size
        unit=Pairs(h,t,y)
        p=rng.uniform(size=h.shape)
        q=rng.uniform(size=h.shape)
        r=unit.score(p,q)
        vals={}
        for index in np.ndindex(h.shape):
            z=index[0]
            first,second=t[0][index],t[1][index]
            if max(first,second)>=h[index]:continue
            visible=int(max(t[2][index],t[3][index])==h[index])
            tag=(z,h[index],first,second,y[index])
            groups=vals.setdefault(tag,[[],[]])
            groups[visible].append((int((p[index]>=.5)!=y[index])-int((q[index]>=.5)!=y[index]),
                                     (p[index]-y[index])**2-(q[index]-y[index])**2))
        total=0
        qsum=np.zeros((2,2))
        for left,right in vals.values():
            nobs=min(len(left),len(right))
            if nobs:
                qsum+=nobs*np.array([np.mean(left,0),np.mean(right,0)])
                total+=nobs
        assert unit.info['mass']==total
        if total:
            mass+=total
            assert np.allclose(qsum*100/total,
                 [[r['error_still'],r['brier_still']],[r['error_opened'],r['brier_opened']]],atol=1.e-10)
        else:
            assert r['error_opened'] is r['error_still'] is None
    assert mass>0
    print(n,'small-grid widest paths;',m,'monotonicity checks;',mass,'matched pairs per side')
