"""Shared 3D building blocks. Axial dimension always comes before y,x."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def runtime(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    return {'seed':seed,'torch':str(torch.__version__),'cuda':torch.version.cuda,
            'hardware':torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
            'precision':'bf16 convolution, fp32 loss and readout'}


def transform(x,t):
    if t&1:
        x=x.flip(-1)
    if t&2:
        x=x.flip(-2)
    if t&4:
        x=x.transpose(-2,-1)
    if t&8:
        x=x.flip(-3)
    return x


def restore(x,t):
    if t&4:
        x=x.transpose(-2,-1)
    return transform(x,t&11)


def conv(c1,c2,k=3,s=1):
    return nn.Sequential(nn.Conv3d(c1,c2,k,s,k//2,bias=False),
                         nn.GroupNorm(min(c2//4,8) if c2%8==0 and c2!=48 else 4,c2),nn.SiLU())


class Res(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.unit=nn.Sequential(conv(c,c),nn.Conv3d(c,c,3,padding=1,bias=False),nn.GroupNorm(4,c))

    def forward(self,x):
        return F.silu(x+self.unit(x))


class VolNet(nn.Module):
    """Compact encoder-decoder with local residual blocks and a 3-scale receptive field."""
    def __init__(self,inputs=5,outputs=1,width=16):
        super().__init__()
        w=width
        self.a=nn.Sequential(conv(inputs,w),Res(w))
        self.b=nn.Sequential(conv(w,w*2,s=2),Res(w*2))
        self.c=nn.Sequential(conv(w*2,w*4,s=2),Res(w*4),Res(w*4))
        self.d=nn.Sequential(conv(w*6,w*2),Res(w*2))
        self.e=nn.Sequential(conv(w*3,w),Res(w))
        self.out=nn.Conv3d(w,outputs,1)

    @staticmethod
    def skip(x,h):
        a=F.interpolate(h,size=x.shape[-3:],mode='nearest')
        return torch.cat((x,a),1).contiguous(memory_format=torch.channels_last_3d)

    def forward(self,x):
        a=self.a(x.contiguous(memory_format=torch.channels_last_3d))
        b=self.b(a)
        c=self.c(b)
        h=self.d(self.skip(b,c))
        return self.out(self.e(self.skip(a,h))).float()


def optimization(net,lr,decay,steps):
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=decay,fused=next(net.parameters()).is_cuda)
    warm=max(1,round(.05*steps))
    def multiplier(n):
        if n<warm:
            return (n+1)/warm
        return .05+.95*(1+np.cos(np.pi*(n-warm)/(steps-warm)))/2
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,multiplier)


def overlap_loss(logits,target,valid):
    dims=(-3,-2,-1)
    y=target.float()
    v=valid.float()
    bce=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*v).sum(dims)/v.sum(dims).clamp_min(1.)
    p=logits.sigmoid()*v
    j=y*v
    dice=1-(2*(p*j).sum(dims)+1)/((p+j).sum(dims)+1)
    return (bce+.5*dice).mean()
