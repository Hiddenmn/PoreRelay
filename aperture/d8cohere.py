"""Lateral coherence within the connected components of an aperture tree.

The field covariance is a product, not a sum of independent spatial
and topological predictions. A learned diversion angle transfers variance
from a branch-wide response to two equal transverse quadratures.
"""
from .d8crown import Model as Crown, prepare, prepare_bank, readout, sensor, depth, observable, BAND, overlap_loss
from .marked import Marked
from .d8balance import isolated_tensor
import torch
from torch import nn
import math
LAB_FILES=('marked.py','d8balance.py','d8route.py','arrival.py')
CHOICES=('adaptive','stationary','scalar','unit','no_access','no_sensor','no_weights',
         'learned','wide','taper','slack','global','geometric','fixed','half',
         'through','switch','location','noangle','side','spectrum','solo')

def coordinates(theta,omega,degree=1):
    h,w=theta.shape[-2:]
    a=omega*(torch.arange(h,device=theta.device,dtype=theta.dtype)-(h-1)/2.)
    b=omega*(torch.arange(w,device=theta.device,dtype=theta.dtype)-(w-1)/2.)
    u=theta.sin()/math.sqrt(2.)
    out=[theta.cos()]
    for q in [a[:,None],b[None,:]]:
        if degree==2:
            q=q/math.sqrt(2.)
            uaxis=q+(b[None,:] if q.shape[0]==h else -a[:,None])/math.sqrt(2.)
        else:
            uaxis=q
        out+=[u*uaxis.cos(),u*uaxis.sin()]
    return torch.cat(out,1)

class Model(Crown):
    def __init__(self,cfg):
        tag=cfg['arm']
        super().__init__(cfg|dict(arm='p2r0_noaux' if tag=='taper' else 'p0r0_noaux'))
        self.name=tag
        self.angle=sensor(7)
        self.rate=nn.Parameter(torch.zeros(()),requires_grad=tag not in ('scalar','stationary','fixed','noangle'))
        if tag in ('scalar','stationary','fixed','learned'):
            self.angle.requires_grad_(False)
        if tag in ('no_sensor','fixed','geometric'):
            self.sensor.requires_grad_(False)
        if tag in ('no_weights','fixed','geometric'):
            self.weights.requires_grad_(False)
        if tag=='fixed':
            self.shape.requires_grad_(False)

    def coefficients(self,x):
        ids,seen,pore,oil=observable(x)
        dry=x.dry.float()
        d,R,mid,dist,I=x.other.float().chunk(5,1)
        _,near=depth(x)
        base=torch.cat([dry,d/5.,R/8.,I/8.],1)
        raw=readout(self.sensor,base)
        b=torch.cat([base,seen,pore,oil],1)
        conf=readout(self.weights,torch.cat([b,near.expand_as(oil)],1))
        r=(d-.5)/R.clamp_min(1.)
        local=torch.cat([base,r,mid/8.,(R-I)/5.],1)
        m=readout(self.angle,b if self.name=='side' else local)
        return ids,seen,d,r,raw,conf,m,near

    def feature(self,d,r,m):
        tag=self.name
        if tag=='scalar':
            return torch.ones_like(m),torch.zeros_like(m)
        omega=math.pi/40.*torch.exp(.7*self.rate.tanh())
        if tag=='wide':omega=.5*omega
        if tag=='half':omega=2.*omega
        theta=(math.pi/4.)*torch.sigmoid(1.3+m)
        if tag=='switch':
            theta=(math.pi/4.)*torch.sigmoid((r-.5)*5.+m)
        if tag=='spectrum':
            theta=(math.pi/2.)*torch.sigmoid(m)
        phi=coordinates(theta,omega,degree=2 if tag=='through' else 1)
        return phi,theta

    def packet(self,x):
        if x.other.size(1)>5:
            return x.other[:,5:].float()
        tag=self.name
        ids,seen,d,r,raw,conf,m,near=self.coefficients(x)
        geo=x.other.float()
        dry=x.dry.float()
        with torch.autocast(device_type=dry.device.type,enabled=False):
            phi,theta=self.feature(d,r,m)
            a=1.4*torch.tanh(raw)
            w=1.5*torch.tanh(conf)
            weight=torch.exp(w+near)
            params=self.law()[None].expand(len(dry),-1)
            g=geo
            if tag=='unit':
                g=g.clone()
                g[:,1:2]=g[:,4:5]=4.*(d>0.).float()
            if tag=='global':
                g=g.clone()
                g[:,1:2]=g[:,4:5]=torch.full_like(d,4.)
            f=Marked.apply(torch.cat([a,weight,phi],1),params,g,dry,ids,BAND)
            M,L,H=f.chunk(3,1)
            A=a+M+L+H
            if tag=='slack':
                A=torch.where(d>0.,3.*torch.tanh(A/3.),A)
            if tag!='no_access':
                A=A.masked_fill(isolated_tensor(x),-6.)
            u=theta if tag=='location' else seen*w
            return torch.cat([A,M,torch.maximum(L,H),torch.minimum(L,H),a,u],1)
    def objective(self,x,target):
        z,a=self.predict(x)
        loss=overlap_loss(z,target>=3,target!=0)
        if self.name=='solo':
            loss=loss+.25*overlap_loss(a,target>=3,target!=0)
        return loss
