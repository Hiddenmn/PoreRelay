"""Conditional binary x0 diffusion baseline, shared noise over overlapping inference tiles."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from .d8plain import channels
from .cohort import BAND
from .volumes import VolNet, overlap_loss
from .packets import check


CHOICES=('ddim',)


DRAWS=2


STEPS=8


def needs_dry(arm):
    return arm in CHOICES


def prepare(x,cfg):
    device=x.low.device
    rng=torch.Generator(device=device).manual_seed(cfg['seed']+102983*x.gap)
    z=torch.randn((len(x.low),DRAWS,x.gap,*x.low.shape[-2:]),device=device,generator=rng)
    x.other=F.pad(z,(0,0,0,0,BAND,BAND))


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.kind=m=cfg['arm']
        self.amplitude=1. if m=='full' else .25
        self.body=VolNet(6+int(needs_dry(m)),1,cfg['width'])

    def raw(self,x,obs,z,a,b):
        v=F.pad(z,(0,0,0,0,BAND,BAND))
        fields=torch.cat([obs,v,a.expand_as(v),b.expand_as(v)],1)
        return x.cut(self.body(fields))

    def objective(self,x,target):
        data=channels(x)
        angle=torch.rand((len(data),1,1,1,1),device=data.device)
        # A quarter of updates start directly at the pure-noise endpoint.
        angle=(angle/.75).clamp(max=1.)*(math.pi*.5)
        a,b=angle.cos().clamp_min(0),angle.sin()
        y=target>=3
        state=(2*y.float()-1)*self.amplitude
        z=a*state+b*torch.randn_like(state)
        raw=self.raw(x,data,z,a,b)
        return overlap_loss(raw,y,target!=0)

    def forward(self,x):
        check(x.other is not None and x.other.shape[1]==DRAWS,'A pre-sampled noise field is required.')
        data=channels(x)
        draws=x.cut(x.other)
        steps=1 if self.kind=='one' else STEPS
        scores=[]
        for z in draws.split(1,dim=1):
            for k in range(steps,0,-1):
                t=math.pi*.5*k/steps
                s=math.pi*.5*(k-1)/steps
                a=z.new_tensor(math.cos(t))
                b=z.new_tensor(math.sin(t))
                p=self.raw(x,data,z,a,b).sigmoid()
                x0=self.amplitude*(2*p-1)
                eps=(z-a*x0)/b
                z=math.cos(s)*x0+math.sin(s)*eps
            scores.append(p)
        return dict(oil=torch.stack(scores).mean(0))
