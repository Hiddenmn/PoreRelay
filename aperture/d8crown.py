"""Aperture-tree model: learned evidence, conditional update and bounded correction."""
from __future__ import annotations
from itertools import product
import torch
from torch import nn
from .throat import render
from .sameheight import render as chain
from .envelope import cached
from .d8plain import observable
from .volumes import VolNet, overlap_loss
from .cohort import BAND


FILES='branch bridgeforest treevidence portmixed forestgrad forestread envelope retained throat sameheight'


POWERS=(0,1,2,4,6,8)


WIDTHS=(0,10,16,25,33)


CONTRASTS=('full','curve','fixed','local','nofilter','notaper','unbound','noaux',
           'nocorrect','nooffset','nosensor','nograd','noskip','single','nodist',
           'nogeom','constant','nohead','edge','noscale','oneband','evidence',
           'nodirect','trunk','nomix','nofeedback','uniform','clear','outer','inner')


CHOICES=[f'p{p}r{r}_{m}' for p,r,m in product(POWERS,WIDTHS,CONTRASTS)]


def prepare_bank(bank,cfg):
    for k,d in bank.dry.items():
        bank.other[k]=torch.as_tensor(cached(d.cpu().numpy()),device=d.device)


def prepare(x,cfg):
    assert len(x.dry)==1
    x.other=torch.as_tensor(cached(x.dry[0,0].cpu().numpy()),device=x.dry.device)[None]


def sensor(n,k=12):
    seq=nn.Sequential(nn.Conv3d(n,k,3,padding=1),nn.SiLU(),nn.Conv3d(k,k,3,padding=1),
                      nn.SiLU(),nn.Conv3d(k,1,1))
    nn.init.zeros_(seq[-1].weight)
    nn.init.zeros_(seq[-1].bias)
    return seq


def readout(m,a,edge=112):
    """Evaluate a radius-2 operator with a matching two-voxel halo."""
    if max(a.shape[-2:])<=edge:
        return m(a.contiguous(memory_format=torch.channels_last_3d)).float()
    tiles=[]
    for i in range(0,a.shape[-2],edge):
        row=[]
        for j in range(0,a.shape[-1],edge):
            u,v=max(i-2,0),max(j-2,0)
            y=m(a[...,u:i+edge+2,v:j+edge+2].contiguous(memory_format=torch.channels_last_3d)).float()
            row.append(y[...,i-u:i-u+edge,j-v:j-v+edge])
        tiles.append(torch.cat(row,-1))
    return torch.cat(tiles,-2)


def depth(x):
    z=torch.arange(x.span,device=x.low.device,dtype=torch.float32)
    h=(torch.minimum(z,z.flip(0))-BAND+1.)[None,None,:,None,None]
    return h.clamp_min(0.)/16.,h.clamp_max(0.)/3.


def average(a,r):
    """Marginalize over independent shifts on the grid, with replicated padding."""
    if not r:
        return a
    q=a.sigmoid()
    for k in (2,3,4):
        n=q.size(k)
        prev=torch.cat([q.narrow(k,0,1),q.narrow(k,0,n-1)],dim=k)
        nxt=torch.cat([q.narrow(k,1,n-1),q.narrow(k,n-1,1)],dim=k)
        q=(1.-2.*r)*q+r*(prev+nxt)
    return torch.logit(q,eps=1.e-5)


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        key,m=cfg['arm'].split('_')
        p,r=key[1:].split('r')
        self.mode=m
        self.gamma0=0. if m=='notaper' else float(p)
        self.r=0. if m=='nofilter' else int(r)/100.
        self.length=1.e4 if m=='nomix' else 100.
        self.sensor=sensor(4)
        self.weights=sensor(8)
        self.shape=nn.Parameter(torch.zeros(2))
        self.body=VolNet(14,1,cfg['width'])
        if m in ('fixed','local','nooffset','constant'):
            self.sensor.requires_grad_(False)
        if m in ('fixed','local','nosensor','constant'):
            self.weights.requires_grad_(False)
        if m in ('fixed','local','noscale'):
            self.shape.requires_grad_(False)
        if m in ('nocorrect','nohead'):
            self.body.requires_grad_(False)

    def law(self):
        alpha,s=1.5*torch.tanh(self.shape)
        return torch.stack([self.gamma0*alpha.exp(),.25*s.exp()])

    def packet(self,x):
        if x.other.size(1)>5:
            return x.other[:,5:].float()
        m=self.mode
        ids,seen,pore,oil=observable(x)
        dry=x.dry.float()
        geo=x.other.float()
        if m=='local':
            return dry.new_zeros(len(dry),6,*dry.shape[2:])
        d,R,_,_,I=geo.chunk(5,1)
        _,near=depth(x)
        base=torch.cat([dry,d/5.,R/8.,I/8.],1)
        raw=readout(self.sensor,base)
        sensor_input=torch.cat([base,seen,pore,oil,near.expand_as(oil)],1)
        conf=readout(self.weights,sensor_input)
        with torch.autocast(device_type=dry.device.type,enabled=False):
            a=1.4*torch.tanh(raw)
            w=1.5*torch.tanh(conf)
            weight=torch.exp(w+near)
            params=self.law()[None].expand(len(dry),-1)
            kernel=chain if m=='curve' else render
            if m=='oneband':
                ids=torch.where(near==0.,ids,0.)
            law=m if m in ('clear','inner','outer','uniform','single') else 'full'
            f=kernel(torch.cat([a,weight],1),params,geo,dry,ids,BAND,length=self.length,mode=law)
            if m=='nograd':
                f=f.detach()
            M,L,H=f.chunk(3,1)
            A=average(a+M+L+H,self.r)
            return torch.cat([A,M,torch.maximum(L,H),torch.minimum(L,H),a,seen*w],1)

    def prepare_full(self,x):
        assert x.other.size(1)==5
        with torch.autocast(device_type=x.low.device.type,dtype=torch.bfloat16,enabled=x.low.is_cuda):
            p=self.packet(x)
        x.other=torch.cat((x.other.float(),p),1)
        return x

    def predict(self,x):
        m=self.mode
        p=self.packet(x)
        with torch.autocast(device_type=p.device.type,enabled=False):
            A,M,L,H,a,w=p.chunk(6,1)
            anchor=x.cut(A).clamp(-6.,6.)
            if m in ('nocorrect','nohead'):
                return anchor,anchor
            _,seen,pore,oil=observable(x)
            d,R,_,_,I=x.other[:,:5].float().chunk(5,1)
            f,_=depth(x)
            if m in ('trunk','nogeom'):
                d=R=I=d*0.
            if m=='nodist':
                f=f*0.
            if m in ('nofeedback','trunk'):
                M=L=H=a=w=d*0.
            if m=='nodirect':
                oil=oil*0.
            z=torch.cat([seen,pore,oil,x.dry.float(),d/5.,R/8.,I/8.,f.expand_as(d),a/1.4,w/1.5,
                         A.sigmoid(),M.sigmoid(),L.clamp(-6.,6.)/4.,H.clamp(-6.,6.)/4.],1)
        delta=x.cut(self.body(z))
        if m in ('noskip','local'):
            y=delta
        elif m=='unbound':
            y=anchor+delta
        else:
            y=anchor+3.*torch.tanh(delta/3.)
        return y,anchor

    def forward(self,x):
        y,a=self.predict(x)
        return dict(oil=y.sigmoid(),proposal=a.sigmoid())

    def objective(self,x,target):
        y=target>=3
        ell,prior=self.predict(x)
        loss=overlap_loss(ell,y,target!=0)
        if self.mode not in ('fixed','local','nocorrect','nohead','noaux'):
            loss=loss+.25*overlap_loss(prior,y,target!=0)
        return loss
