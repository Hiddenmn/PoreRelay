"""Can a shortest-distance readout resolve a common-aperture ambiguity?

The two added channels are data, not fitted parameters. The conditional
layer is identical to the crown model, and the distance-only counterfactual
keeps the channels while replacing the conditional layer by zeros."""
from __future__ import annotations
from itertools import product
import numpy as np
import torch
from .d8crown import Model as Crown, prepare, prepare_bank, observable, depth, VolNet, POWERS, WIDTHS, BAND
from .fluidfront import distances


KINDS=('near','extra','far','contrast','none')


VARIABLES=('full','curve','local','fixed','nocorrect','notaper','noaux','unbound',
           'nomix','nograd','nofilter','nooffset','nosensor','nogeom','nofeedback','noskip',
           'nofront','noscale','oneband','uniform','nodirect','noscore','straight')


CHOICES={f'p{p}r{r}_{k}_{m}' for p,r,k,m in product(POWERS,WIDTHS,KINDS,VARIABLES)}


def fronts(x,kind='near',blind=False):
    p=x.cut(x.dry)>=.5
    if blind:
        p=torch.ones_like(p)
    a=x.low[:,0,-1].cpu().numpy()
    b=x.high[:,0,0].cpu().numpy()
    d=np.stack([distances(h,l,r) for h,l,r in zip(p[:,0].cpu().numpy(),a,b)])
    u=torch.as_tensor(d,device=x.low.device)
    if kind in ('extra','contrast'):
        t=torch.arange(x.gap,device=u.device,dtype=u.dtype)
        u=u-(1.+torch.minimum(t,t.flip(0)))[None,None,:,None,None]
    score=torch.exp(-u/(24. if kind=='far' else 12.))
    if kind=='contrast':
        o,w=score.chunk(2,1)
        score=torch.cat((o-w,torch.maximum(o,w)),1)
    return torch.nn.functional.pad(score,(0,0,0,0,BAND,BAND))


class Model(Crown):
    def __init__(self,cfg):
        level,self.kind,m=cfg['arm'].split('_')
        super().__init__(cfg|dict(arm=level+'_'+m))
        self.body=VolNet(16,1,cfg['width'])
        if m=='nocorrect':
            self.body.requires_grad_(False)

    def packet(self,x):
        if x.other.size(1)>5:
            assert x.other.size(1)==13
            return x.other[:,5:].float()
        p=super().packet(x)
        if self.mode in ('nofront','nocorrect','nodirect') or self.kind=='none':
            extra=p.new_zeros(len(p),2,*p.shape[2:])
        else:
            extra=fronts(x,self.kind,self.mode=='straight')
        return torch.cat((p,extra),1)

    def predict(self,x):
        m=self.mode
        p=self.packet(x)
        with torch.autocast(device_type=p.device.type,enabled=False):
            A,M,L,H,a,w=p[:,:6].chunk(6,1)
            anchor=x.cut(A).clamp(-6.,6.)
            if m=='nocorrect':
                return anchor,anchor
            _,seen,pore,oil=observable(x)
            d,R,_,_,I=x.other[:,:5].float().chunk(5,1)
            f,_=depth(x)
            if m=='nogeom':
                d=R=I=d*0.
            if m=='nofeedback':
                M=L=H=a=w=d*0.
            if m=='noscore':
                a=w=d*0.
            if m=='nodirect':
                oil=oil*0.
            z=torch.cat([seen,pore,oil,x.dry.float(),d/5.,R/8.,I/8.,f.expand_as(d),a/1.4,w/1.5,
                         A.sigmoid(),M.sigmoid(),L.clamp(-6.,6.)/4.,H.clamp(-6.,6.)/4.,p[:,6:]],1)
        delta=x.cut(self.body(z))
        if m in ('noskip','local'):
            y=delta
        elif m=='unbound':
            y=anchor+delta
        else:
            y=anchor+3.*torch.tanh(delta/3.)
        return y,anchor
