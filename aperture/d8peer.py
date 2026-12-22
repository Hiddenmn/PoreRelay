"""MONAI architectures for the common dry + observed-side interface."""
from __future__ import annotations
import sys
import torch
from torch import nn
import torch.nn.functional as F
from .packets import ROOT, read, check, validated
from .volumes import VolNet, overlap_loss
from .d8plain import channels


CHOICES=('segresnet','swin')


def needs_dry(arm):
    return arm in CHOICES


def libraries():
    sys.path.append(str(ROOT/'optional'))
    import monai
    from monai.networks.nets import SegResNet,SwinUNETR
    import einops
    expected=read(ROOT/'protocols/learned_baselines_v001.json')
    check(expected['library']=={'monai':monai.__version__,'einops':einops.__version__},'Use declared MONAI and einops')
    loc=type(ROOT)(monai.__file__).parent/'networks/nets'
    for name,h in expected['architecture_sha256'].items():
        validated(loc/name,h)
    return {'segresnet':(SegResNet,expected['architectures']['segresnet_prior']),
            'swin':(SwinUNETR,expected['architectures']['swin_unetr_prior'])}


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        arm=cfg['arm']
        self.key=arm.split('_')[0]
        n=3+int(needs_dry(arm))
        if self.key=='large':
            self.body=VolNet(n,1,32)
        else:
            typ,args=libraries()[self.key]
            args={k:tuple(v) if isinstance(v,list) else v for k,v in args.items()}
            self.body=typ(in_channels=n,out_channels=1,**args)
        self.multiple={'swin':32,'segresnet':8,'large':4}[self.key]

    def logits(self,x):
        a=channels(x)
        n=a.shape[-3:]
        p=[(-d)%self.multiple for d in n]
        pad=tuple(i for d in p[::-1] for i in (d//2,d-d//2))
        v=F.pad(a,pad) if any(p) else a
        out=self.body(v.contiguous(memory_format=torch.channels_last_3d)).float()
        slices=tuple(slice(k//2,k//2+d) for k,d in zip(p,n))
        return x.cut(out[(slice(None),slice(None))+slices])

    def forward(self,x):
        return dict(oil=self.logits(x).sigmoid())

    def objective(self,x,target):
        return overlap_loss(self.logits(x),target>=3,target!=0)
