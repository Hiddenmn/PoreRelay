"""Public 3-D architectures, with or without matched geometric side channels."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .packets import ROOT, validated
from .d8peer import libraries
from .d8plain import channels
from .volumes import overlap_loss
from .d8canopy import prepare as prep_dry, prepare_bank as prep_bank


FILES='d8peer envelope d8canopy d8front d8condition portloss portgraph'


KINDS=('dyn','resdyn','dynds','deconv','swin','segres','reslarge','enh')


CHOICES=('dynds','dynds_dry','deconv_dry')


def needs_dry(m):
    return True


def prepare(x,cfg):
    if '_dry' in cfg['arm']:
        prep_dry(x,cfg)


def prepare_bank(bank,cfg):
    if '_dry' in cfg['arm']:
        prep_bank(bank,cfg)


def backend(kind,n):
    public=libraries()
    if kind in ('dyn','dynds','resdyn','reslarge'):
        import monai
        base=type(ROOT)(monai.__file__).parent/'networks/nets'
        validated(base/'dynunet.py','4b60d7fed6f2edee620872fbaba5fa7febd3e87c0fead6dbda546af601d5276e')
        from monai.networks.nets import DynUNet
        filters=[24,48,96,192,256] if kind=='reslarge' else [24,48,96,192]
        args=dict(spatial_dims=3,in_channels=n,out_channels=1,kernel_size=[3]*len(filters),
                  strides=[1]+[2]*(len(filters)-1),upsample_kernel_size=[2]*(len(filters)-1),
                  filters=filters,deep_supervision=kind=='dynds',res_block=kind.startswith('res'))
        return DynUNet(**args),2**(len(filters)-1)
    typ,args=public['swin' if kind=='swin' else 'segresnet']
    args={k:tuple(v) if isinstance(v,list) else v for k,v in args.items()}
    if kind in ('deconv','enh'):
        args['upsample_mode']='deconv'
    if kind=='enh':
        args['init_filters']=24
    return typ(in_channels=n,out_channels=1,**args),32 if kind=='swin' else 8


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        k,*mods=cfg['arm'].split('_')
        self.kind=k
        self.support='dry' in mods
        n=4+3*int(self.support)
        self.net,self.multiple=backend(k,n)

    def logits(self,x):
        a=channels(x)
        if self.support:
            w,R,_,_,I=x.other.float().chunk(5,1)
            a=torch.cat((a,w/5.,R/8.,I/8.),1)
        n=a.shape[-3:]
        p=[(-d)%self.multiple for d in n]
        pad=tuple(u for d in p[::-1] for u in (d//2,d-d//2))
        u=F.pad(a,pad) if any(p) else a
        h=self.net(u.contiguous(memory_format=torch.channels_last_3d)).float()
        slices=tuple(slice(i//2,i//2+j) for i,j in zip(p,n))
        q=h[(...,)+slices]
        return x.cut(q) if q.ndim==5 else [x.cut(v) for v in q.unbind(dim=1)]

    def objective(self,x,target):
        y=target>=3
        ok=target!=0
        p=self.logits(x)
        if isinstance(p,list):
            w=[.5**i for i in range(len(p))]
            return sum(t*overlap_loss(v,y,ok) for t,v in zip(w,p))/sum(w)
        return overlap_loss(p,y,ok)

    def forward(self,x):
        return dict(oil=self.logits(x).sigmoid())
