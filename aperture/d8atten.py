"""Two-band interpretation of learned exponential surface conditioning.

The reference is Meng et al. (2026), eqs. 12--15, doi:10.1029/2025JH001101.
This is an adaptation, not a reproduction of three-orthogonal-face pore
generation. Two parallel oil/pore bands are embedded, their features decay
from the corresponding inner face, and the 3-D dry scan is an input channel.
The Gaussian denoising task, schedule and output are those of d8denoise."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import nn
from .d8denoise import Model as Denoiser, prepare as gaussian_noise
from .d8plain import channels
from .volumes import VolNet, overlap_loss
from .cohort import BAND


CHOICES=('ddim',)


def needs_dry(arm):
    return arm in CHOICES


def prepare(x,cfg):
    if 'det' not in cfg['arm']:
        gaussian_noise(x,cfg)


def planar(a,b):
    # Unit depth: mathematically Conv2d, compatible with the three-dimensional memory layout.
    return nn.Sequential(nn.Conv3d(a,b,(1,3,3),padding=(0,1,1),bias=False),
                         nn.GroupNorm(4,b),nn.SiLU())


class Attenuation(nn.Module):
    def __init__(self,width,counts):
        super().__init__()
        self.encoder=nn.Sequential(planar(BAND*2,width),planar(width,width))
        self.projects=nn.ModuleList([nn.Conv3d(width,c,1) for c in counts])
        self.rate=nn.Parameter(torch.full((len(counts),),math.log(math.expm1(.10))))

    def encode(self,x):
        # Collapse the eight depth planes into feature channels, outermost first on both sides.
        r=torch.cat([x.low,x.high.flip(2)],0)
        c=torch.cat([(r>=2).float(),(r>=3).float()],2).transpose(1,2)
        return self.encoder(c.contiguous(memory_format=torch.channels_last_3d))

    def forward(self,x,layer,h,depth):
        v=x.shape[-3]
        rez=F.interpolate(h[:,:,0],size=x.shape[-2:],mode='bilinear',align_corners=False)
        low,high=self.projects[layer](rez[:,:,None]).chunk(2,0)
        offset=BAND*v/depth
        z=(torch.arange(v,device=x.device,dtype=torch.float32)+1.-offset).clamp_min_(0.)
        mask=torch.exp(-F.softplus(self.rate[layer])*z).to(x.dtype).view(1,1,v,1,1)
        return x+low*mask+high*mask.flip(2)


class Model(Denoiser):
    def __init__(self,cfg):
        nn.Module.__init__(self)
        self.tag=cfg['arm']
        self.kind='ddim'
        self.direct='det' in self.tag
        self.amplitude=.25
        w=cfg['width']
        n=3+int(needs_dry(self.tag))+int(not self.direct)*3
        self.body=VolNet(n,1,w)
        self.inject=Attenuation(w,[w,2*w,4*w,2*w,w])

    def raw(self,x,obs,z=None,a=None,b=None):
        if z is not None:
            v=F.pad(z,(0,0,0,0,BAND,BAND))
            obs=torch.cat([obs,v,a.expand_as(v),b.expand_as(v)],1)
        A=self.inject
        u=self.body
        h=A.encode(x)
        s=A(u.a(obs.contiguous(memory_format=torch.channels_last_3d)),0,h,x.span)
        t=A(u.b(s),1,h,x.span)
        r=A(u.c(t),2,h,x.span)
        f=A(u.d(u.skip(t,r)),3,h,x.span)
        result=A(u.e(u.skip(s,f)),4,h,x.span)
        return x.cut(u.out(result).float())

    def objective(self,x,target):
        if self.direct:
            return overlap_loss(self.raw(x,channels(x)),target>=3,target!=0)
        return super().objective(x,target)

    def forward(self,x):
        if self.direct:
            return dict(oil=self.raw(x,channels(x)).sigmoid())
        return super().forward(x)
