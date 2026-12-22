"""MedNeXt-S, from MONAI's public implementation with the same patching contract."""
from __future__ import annotations
from torch import nn
from .packets import ROOT, validated
from .d8arch import Model as Baseline, prepare, prepare_bank, needs_dry
from .d8peer import libraries


CHOICES=('small_dry',)


class Model(Baseline):
    def __init__(self,cfg):
        nn.Module.__init__(self)
        k,*mods=cfg['arm'].split('_')
        assert k=='small'
        self.kind=k
        self.support='dry' in mods
        n=4+3*int(self.support)
        libraries()
        import monai
        base=type(ROOT)(monai.__file__).parent/'networks'
        validated(base/'nets'/'mednext.py','b2fb08934747ecc74d23c16bede3f660cf23d48049da9685ee6ff6556a4b399e')
        validated(base/'blocks'/'mednext_block.py','18a685911be6868efdcb1c1f632792689b4716d935f39758d2d038feb3e7b100')
        from monai.networks.nets.mednext import create_mednext
        self.net=create_mednext('S',spatial_dims=3,in_channels=n,out_channels=1,kernel_size=3,deep_supervision=False)
        self.multiple=16
