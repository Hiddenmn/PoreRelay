"""Transparent controls. A prediction never sees a measured plane from the gap."""
from __future__ import annotations
import torch
from torch import nn
from .d8data import Sample, BAND
from .volumes import VolNet, overlap_loss


ARMS=('dry','pore_dry','cascade_dry')


def needs_dry(arm):
    return arm in ARMS


def observable(x:Sample):
    r=x.observed()
    side=torch.zeros_like(r,dtype=torch.float32)
    side[:,:,:BAND]=1
    side[:,:,-BAND:]=1
    return r,side,(r>=2).float(),(r>=3).float()


def channels(x,pore_only=False):
    r,side,pore,oil=observable(x)
    a=[side,pore]
    if not pore_only:
        a+=[oil]
    if x.dry is not None:
        a.append(x.dry.float())
    return torch.cat(a,1)


class Simple(nn.Module):
    """Paired residual U-Nets; in a cascade the first model is separately fitted and frozen."""
    def __init__(self,cfg,teacher=None,backbone=VolNet):
        super().__init__()
        self.kind=m=cfg['arm']
        assert m in ARMS
        self.geometry=m.startswith('pore')
        self.cascade=m.startswith('cascade')
        self.factor=m.startswith('factor')
        self.dry=needs_dry(m)
        size=3-int(self.geometry)+int(self.dry)+self.cascade
        self.body=backbone(size,2 if self.factor else 1,cfg['width'])
        if self.cascade:
            if teacher is None:
                teacher=Simple({**cfg,'arm':'pore_dry'})
            self.teacher=teacher.requires_grad_(False).eval()

    def raw(self,x):
        assert (x.dry is not None)==self.dry
        inp=channels(x,self.geometry)
        if self.cascade:
            with torch.no_grad():
                q=self.teacher.eval()(x)['pore']
                qm=torch.cat(((x.low>=2).float(),q,(x.high>=2).float()),2)
            inp=torch.cat((inp,qm),1)
        a=x.cut(self.body(inp)).float()
        if self.cascade:
            return a,q
        if self.factor:
            return a.chunk(2,dim=1)
        return (a,)

    def forward(self,x):
        a,*rest=self.raw(x)
        p=a.sigmoid()
        if self.geometry:
            return dict(pore=p)
        if self.cascade or self.factor:
            q=rest[0] if self.cascade else rest[0].sigmoid()
            return dict(oil=p*q,pore=q,given=p)
        return dict(oil=p)

    def objective(self,x,target):
        a,*rest=self.raw(x)
        valid=target!=0
        pore=target>=2
        oil=target>=3
        if self.geometry:
            return overlap_loss(a,pore,valid)
        if self.factor:
            return overlap_loss(a,oil,pore)+overlap_loss(rest[0],pore,valid)
        if self.cascade:
            return overlap_loss(a,oil,pore)
        return overlap_loss(a,oil,valid)
