"""Learned tree-filter control with the same aperture geometry and correction.

The conditional fit is replaced by normalized, correlation-weighted oil
counts. Scores use K_ik / sqrt(K_ii K_kk). The support is all observed
dry-pore sites. A one-step quadratic model is a separate control."""
from __future__ import annotations
import torch
from .d8crown import Model as Base, prepare_bank, prepare, readout, depth, average, observable, BAND, POWERS, WIDTHS, render
from .poolgrad import Sums


CHOICES={f'p{p}r{r}_{v}' for p in POWERS for r in WIDTHS for v in ('full','one','two','fixed','wide')}


def predict(y,s,padding,b):
    l,r=y[:,:2],y[:,2:]
    n=y.size(2)
    d=torch.arange(n,device=y.device,dtype=torch.float32)-b+1.
    d=d.clamp(0,n-2*b+1)[None,None,:,None,None]
    low=torch.exp(-d/100.)*l
    high=torch.exp(-d.flip(2)/100.)*r
    def score(o):
        return torch.log((o[:,:1]+s)/(o[:,1:]+s))
    return torch.where(padding,score(low+high),-5.),score(low),score(high)


class Model(Base):
    def packet(self,x):
        if x.other.size(1)>5:
            return x.other[:,5:].float()
        dry=x.dry.float()
        geo=x.other.float()
        ids,seen,pore,oil=observable(x)
        d,R,_,_,I=geo.chunk(5,1)
        _,near=depth(x)
        base=torch.cat([dry,d/5.,R/8.,I/8.],1)
        raw=readout(self.sensor,base)
        conf=readout(self.weights,torch.cat([base,seen,pore,oil,near.expand_as(oil)],1))
        with torch.autocast(device_type=dry.device.type,enabled=False):
            a=1.4*torch.tanh(raw)
            w=1.5*torch.tanh(conf)
            weight=torch.exp(w+near)
            pars=self.law()
            if self.mode in ('one','two'):
                m=1 if self.mode=='one' else 2
                U=render(torch.cat([a,weight],1),pars[None].expand(len(dry),-1),geo,dry,ids,BAND,
                         length=self.length,iterations=m)
                M,L,H=U.chunk(3,1)
                A=average(a+M+L+H,self.r)
            else:
                h=torch.round(1.5*(R+I)).short()
                g,s=pars.unbind()
                f=Sums.apply(h,ids,weight,g,BAND)
                pseudo=(.025 if self.mode=='wide' else .25)/s
                M,L,H=predict(f,pseudo,h>0,BAND)
                A=average(a+M,self.r)
            return torch.cat([A,M,torch.maximum(L,H),torch.minimum(L,H),a,seen*w],1)
