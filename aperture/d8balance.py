"""Separate evidence for access from local redistribution of a fitted oil field.

The route cost sees the global aperture prediction. It may move mass within
a crop but a specimen-specific Bernoulli intercept is solved jointly with
each correction. No real oil count is passed to the model.
"""
from .d8route import Model as Routes,prepare_bank,prepare
from .d8crown import depth,observable,readout,render,BAND,VolNet,Model as Crown
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import label
LAB_FILES=('arrival.py','d8route.py')
CHOICES=('full','fixed','no_route','free','no_access','gate','unbound','slices','direct','wood')

def isolated(dry,ids):
    # Every lateral crop edge is censored, not treated as a solid wall.
    comp,n=label(dry>=.5)
    unknown=np.ones(n+1,bool)
    unknown[0]=False
    for z in (comp[[0,-1]],comp[:,(0,-1)],comp[:,:,(0,-1)],comp[ids>=3]):
        unknown[np.unique(z)]=False
    return unknown[comp]

def isolated_tensor(x):
    dry=x.dry[:,0].detach().cpu().numpy()
    ids=x.observed()[:,0].cpu().numpy()
    arr=np.stack([isolated(d,l) for d,l in zip(dry,ids)])
    return torch.from_numpy(arr).to(x.low.device)[:,None]

class Rebalance(torch.autograd.Function):
    """Implicit gradients of a monotone scalar Bernoulli moment equation."""
    @staticmethod
    def forward(ctx,prior,adjust,mask,perplane):
        dims=(-2,-1) if perplane else (-3,-2,-1)
        p=prior.sigmoid()
        m=mask.to(dtype=prior.dtype)
        base=(m*p).sum(dims,keepdim=True)
        shift=torch.zeros_like(base)
        raw=prior+adjust
        lo=shift-8.
        hi=shift+8.
        for k in range(15):
            q=(raw+shift).sigmoid()
            f=(m*q).sum(dims,keepdim=True)-base
            slope=(q*(1.-q)*m).sum(dims,keepdim=True)
            lo=torch.where(f<0.,shift,lo)
            hi=torch.where(f>0.,shift,hi)
            step=shift-f/slope.clamp_min(1.e-6)
            shift=torch.where((step<lo)|(step>hi),.5*(lo+hi),step)
        y=raw+shift*m
        r=y.sigmoid()
        ctx.dims=dims
        ctx.save_for_backward(m,p*(1-p)*m,r*(1-r)*m)
        return y

    @staticmethod
    def backward(ctx,v):
        m,h,q=ctx.saved_tensors
        dims=ctx.dims
        b=(v*m).sum(dims,keepdim=True)/q.sum(dims,keepdim=True).clamp_min(1.e-8)
        offset=v-b*q
        return offset+b*h,offset,None,None

class Model(Routes):
    def __init__(self,cfg):
        variant=cfg['arm']
        kind={'fixed':'fixed','no_route':'no_path','gate':'no_path',
              'direct':'no_tree','wood':'curve'}.get(variant,'path')
        super().__init__(cfg|dict(arm=kind))
        self.option=variant

    def packet(self,x):
        if x.other.size(1)>5:
            return x.other[:,5:].float()
        p=super().packet(x)
        mask=isolated_tensor(x) if self.option!='no_access' else torch.zeros_like(x.dry,dtype=torch.bool)
        return torch.cat([p,mask.float()],1)

    def predict(self,x):
        p=self.packet(x)
        mask=p[:,10:11]>.5
        with torch.autocast(device_type=p.device.type,enabled=False):
            A,M,L,H,a,w=p[:,:6].chunk(6,1)
            A=A.masked_fill(mask,-5.)
            anchor=x.cut(A).clamp(-6.,6.)
            _,seen,pore,oil=observable(x)
            d,R,_,_,I=x.other[:,:5].float().chunk(5,1)
            f,_=depth(x)
            z=torch.cat([seen,pore,oil,x.dry.float(),d/5.,R/8.,I/8.,f.expand_as(d),a/1.4,w/1.5,
                         A.sigmoid(),M.sigmoid(),L.clamp(-6.,6.)/4.,H.clamp(-6.,6.)/4.,p[:,6:10]],1)
        delta=x.cut(self.body(z))
        supported=x.cut((d>0.)&~mask)
        adj=3.*torch.tanh(delta/3.)
        if self.option=='direct':
            y=delta
        elif self.option in ('free','gate'):
            y=anchor+adj
        elif self.option=='unbound':
            y=Rebalance.apply(anchor,5.*torch.tanh(delta/5.),supported,False)
        else:
            y=Rebalance.apply(anchor,adj,supported,self.option=='slices')
        return y.masked_fill(x.cut(mask),-7.),anchor
