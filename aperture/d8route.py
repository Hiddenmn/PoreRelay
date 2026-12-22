"""Trainable phase arrival paths conditioned on the aperture-tree fit."""
from .d8crown import Model as Crown, prepare, prepare_bank, readout, observable, depth, BAND, VolNet
from .arrival import fronts
import torch
from torch import nn
from torch.nn.functional import pad

LAB_FILES=('arrival.py',)
CHOICES=('path','fixed','no_path','no_tree','no_feedback','no_bound','curve','shared')

class Model(Crown):
    def __init__(self,cfg):
        tag=cfg['arm']
        base={'curve':'curve','no_tree':'local'}.get(tag,'noaux')
        super().__init__(cfg|dict(arm='p0r0_'+base))
        self.variant=tag
        self.body=VolNet(18,1,cfg['width'])
        self.price=nn.Sequential(nn.Conv3d(6,12,3,padding=1),nn.SiLU(),
                                 nn.Conv3d(12,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,2,1))
        nn.init.zeros_(self.price[-1].weight)
        nn.init.zeros_(self.price[-1].bias)
        if tag in ('fixed','no_path'):
            self.price.requires_grad_(False)

    def objective(self,x,target):
        from .volumes import overlap_loss
        y,_=self.predict(x)
        return overlap_loss(y,target>=3,target!=0)

    def packet(self,x):
        if x.other.size(1)>5:
            return x.other[:,5:].float()
        p=super().packet(x)
        tag=self.variant
        if tag=='no_path':
            arr=p.new_zeros(len(p),4,*p.shape[2:])
        else:
            d,R,_,_,I=x.other.float().chunk(5,1)
            q=p[:,:2].sigmoid()-.5
            if tag=='no_feedback':
                q=q*0.
            inp=torch.cat([x.dry.float(),d/5,R/8,I/8,q],1)
            raw=x.cut(readout(self.price,inp))
            if tag=='shared':
                raw=raw.mean(1,keepdim=True).expand_as(raw)
            with torch.autocast(device_type=raw.device.type,enabled=False):
                c=torch.exp(1.6*torch.tanh(raw.float()))
                time=fronts(x,c)
                elapsed=time.clamp(max=96.)
                oi,wa=elapsed.chunk(2,1)
                margin=(wa-oi)/(4.+oi+wa)
                arr=torch.cat([torch.exp(-elapsed/14.),margin,
                               torch.isfinite(time[:,:1]).float()],1)
                arr=pad(arr,(0,0,0,0,BAND,BAND))
        return torch.cat([p,arr],1)

    def predict(self,x):
        p=self.packet(x)
        with torch.autocast(device_type=p.device.type,enabled=False):
            A,M,L,H,a,w=p[:,:6].chunk(6,1)
            anchor=x.cut(A).clamp(-6.,6.)
            _,seen,pore,oil=observable(x)
            d,R,_,_,I=x.other[:,:5].float().chunk(5,1)
            f,_=depth(x)
            z=torch.cat([seen,pore,oil,x.dry.float(),d/5.,R/8.,I/8.,f.expand_as(d),a/1.4,w/1.5,
                         A.sigmoid(),M.sigmoid(),L.clamp(-6.,6.)/4.,H.clamp(-6.,6.)/4.,p[:,6:]],1)
        delta=x.cut(self.body(z))
        if self.variant in ('no_tree','no_bound'):
            y=anchor+delta
        else:
            y=anchor+3.*torch.tanh(delta/3.)
        return y,anchor
