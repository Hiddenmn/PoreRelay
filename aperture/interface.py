"""Learn an interface update on the observed volume and transport it into the gap.

The two measured bands supply both the response and the neighbourhoods in the
fit. The learned coefficients are shared by every hidden site and iteration.
This is the inference operator; no hidden target enters its API.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from .cohort import BAND

def average(x,side,dim):
    kernel=(side if dim==3 else 1,side,side)
    if x.is_cuda:
        return F.avg_pool3d(x,kernel,1,tuple(j//2 for j in kernel))
    from scipy.ndimage import uniform_filter
    return torch.from_numpy(uniform_filter(x.numpy(),(1,1,*kernel),mode='constant'))

def rings(x,dim=3):
    c3,c5=3**dim,5**dim
    u=average(x,3,dim)*c3
    v=average(x,5,dim)*c5
    return ((u-x)/(c3-1)).clamp_(0,1),((v-u)/(c5-c3)).clamp_(0,1)

def regress(geo,a,b,y,linear=False):
    # Work near the interface only; sites outside the active set are untouched.
    columns=[torch.ones_like(a),*geo,a,b]
    if not linear:columns.extend((a*a,b*b,*(a*h for h in geo)))
    X=torch.stack(columns).double()
    y=y.double()
    I=torch.eye(len(columns),device=X.device,dtype=X.dtype)
    w=X.new_zeros(len(columns))
    for _ in range(7):
        p=(X.T@w).sigmoid()
        v=(p*(1.-p)).clamp_min_(.005)
        g=X@(y-p)-w
        H=(X*v)@X.T+I
        w=w+torch.linalg.solve(H,g)
    if linear:w=F.pad(w,(0,6))
    return w.float()

class Interface:
    def __init__(self,x,closed,linear=False,planar=False):
        if x.low.shape[0]!=1 or x.low.size(2)!=BAND or x.high.size(2)!=BAND:
            raise ValueError('One field, with both observed bands, is required.')
        obs=x.observed()
        valid=obs>0
        planes=valid.any((-1,-2),keepdim=True).float()
        within=F.avg_pool3d(planes,(5,1,1),1,(2,0,0))>.99
        thick=bool(within[:,:,:BAND].any() and within[:,:,-BAND:].any())
        self.dim=2 if planar or not thick else 3
        dry=x.dry.float()
        d,r=x.other[:,:2].float().chunk(2,1)
        features=(dry,d/r.clamp_min(1.),d/5.,average(dry,3,self.dim))
        if dry.is_cuda:
            near=F.max_pool3d(dry,3,1,1)>=.5
        else:
            from scipy.ndimage import maximum_filter
            near=torch.from_numpy(maximum_filter(dry.numpy(),(1,1,3,3,3),mode='constant')>=.5)
        domain=near & ~closed
        learn=domain & valid
        if self.dim==3:learn=learn & within
        self.update=x.cut(domain).contiguous()
        self.obs=(obs>=3).float()
        self.beta=None
        if not bool(learn.any()):return
        a,b=rings(self.obs,self.dim)
        spec=[h[learn] for h in features]
        self.set_coefficients(regress(spec,a[learn],b[learn],self.obs[learn],linear),features,x)

    def set_coefficients(self,coef,features,x):
        self.beta=coef
        base=coef[0]
        slope=coef[5]
        for k,h in enumerate(features):
            base=base+coef[k+1]*x.cut(h)
            slope=slope+coef[k+9]*x.cut(h)
        self.base=base
        self.slope=slope

    def trace(self,initial,steps):
        if initial.shape!=self.update.shape:
            raise ValueError('Expected a gap probability volume, B x 1 x depth x H x W.')
        q=self.obs.clone()
        field=q[:,:,BAND:-BAND]
        field.copy_(initial)
        yield field
        c=self.beta
        for _ in range(steps):
            if c is not None:
                a,b=rings(q,self.dim)
                u,v=a[:,:,BAND:-BAND],b[:,:,BAND:-BAND]
                y=self.base+u*(self.slope+c[7]*u)+v*(c[6]+c[8]*v)
                field.copy_(torch.where(self.update,y.sigmoid(),field))
            yield field

    @torch.inference_mode()
    def apply(self,p,steps):
        for y in self.trace(p,steps):pass
        return y.contiguous()

def probability(raw,x):
    return torch.as_tensor(raw,dtype=torch.float32,device=x.dry.device)[None,None]
