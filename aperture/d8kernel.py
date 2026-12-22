"""A purpose-matched dense GP comparator for nonlocal interpolation.

Inspired by Johnander et al. (ECCV 2022), not their 2-D model or checkpoint:
encode a continuous support response and predict it by Gaussian process
regression in learned feature space; provide posterior mean and marginal
variance to a 3-D decoder. The support sites are on the observed bands."""
from __future__ import annotations
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F
from .d8crown import prepare, prepare_bank, readout, depth, observable, VolNet, overlap_loss, BAND


CHOICES=['space','visual','layer','narrow','local','smooth','precise']


@contextmanager
def exact_matmul():
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def kernel(x,y):
    d2=x.square().sum(2,keepdim=True)+y.square().sum(2)[:,None]-2.*torch.bmm(x,y.transpose(1,2))
    return torch.exp(-.5*d2.clamp_min(0.))


def regress(x,m,f,noise=.1,batch=512):
    assert x.ndim==3 and m.shape[0]==f.shape[0]==x.shape[0]
    assert m.shape[1]==f.shape[1]
    with exact_matmul():
        c=kernel(m,m)
        I=torch.eye(c.size(1),dtype=c.dtype,device=c.device)
        L=torch.linalg.cholesky(c+noise*I)
        U=torch.linalg.solve_triangular(L,f,upper=False)
        output=[]
        for v in x.split(batch,dim=1):
            Z=torch.linalg.solve_triangular(L,kernel(m,v),upper=False)
            mean=torch.bmm(Z.transpose(1,2),U)
            var=(1.-Z.square().sum(1)).clamp_min(0.)
            output.append(torch.cat((mean,var[:,:,None]),2))
        return torch.cat(output,1)


def stem(k,n):
    return nn.Sequential(nn.Conv3d(k,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,16,3,padding=1),
                         nn.SiLU(),nn.Conv3d(16,n,1))


def context(x):
    ids,seen,pore,oil=observable(x)
    d,R,_,_,I=x.other[:,:5].float().chunk(5,1)
    f,_=depth(x)
    a=torch.cat([x.dry.float(),d/5.,R/8.,I/8.],dim=1)
    return a,torch.cat([pore,oil,seen],dim=1),f.expand_as(d)


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.mode=cfg['arm']
        self.key=stem(4,8)
        self.value=stem(3,6)
        self.body=VolNet(17,1,cfg['width'])
        self.length=nn.Parameter(torch.zeros(2))
        self.n=4 if self.mode=='local' else 8
        self.tile=self.mode=='local'

    def mapping(self,x,a,b):
        n=self.n
        q=F.avg_pool3d
        key=readout(self.key,a)
        val=readout(self.value,b)
        with torch.autocast(device_type=a.device.type,enabled=False):
            pos=q(a,n,n)
            B,_,z,y,w=pos.shape
            loc=torch.stack(torch.meshgrid(*[torch.arange(s,device=a.device,dtype=torch.float32)
                                               for s in (z,y,w)],indexing='ij'),0)[None]
            loc=loc-loc.mean((2,3,4),keepdim=True)
            beta,amp=torch.exp(torch.tanh(self.length))
            ell=14. if self.mode=='narrow' else (38. if self.mode=='smooth' else 22.)
            xyz=loc.expand(B,-1,-1,-1,-1)*(0. if self.mode=='visual' else (n/ell)*beta)
            if self.mode=='layer':
                xyz=xyz*xyz.new_tensor([1.,0.,0.])[None,:,None,None,None]
            f=torch.cat([q(key,n,n).tanh()*amp,pos,xyz],dim=1)
            g=torch.cat([q(val,n,n),q(b[:,:2],n,n)],dim=1)
            assert z*n==a.size(2) and w*n==a.size(4) and y*n==a.size(3)
            def points(f):
                return f.flatten(2).transpose(1,2)
            def support(x):
                return points(torch.cat([x[:,:,:BAND//n],x[:,:,-(BAND//n):]],2))
            v=regress(points(f),support(f),support(g),.03 if self.mode=='precise' else .1)
            u=v.transpose(1,2).reshape(B,9,z,y,w)
            return F.interpolate(u,scale_factor=n,mode='trilinear',align_corners=False)

    def prepare_full(self,x):
        if not self.tile:
            with torch.autocast(device_type=x.low.device.type,dtype=torch.bfloat16,enabled=x.low.is_cuda):
                a,b,_=context(x)
                features=self.mapping(x,a,b)
                x.other=torch.cat([x.other.float(),features],1)
        return x

    def predict(self,x):
        a,b,d=context(x)
        p=x.other[:,5:].float() if x.other.size(1)>5 else self.mapping(x,a,b)
        return x.cut(self.body(torch.cat([a,b,d,p],1)))

    def forward(self,x):
        return dict(oil=self.predict(x).sigmoid())

    def objective(self,x,target):
        return overlap_loss(self.predict(x),target>=3,target!=0)
