"""Keep zero, one or four observed sections per band at training and evaluation."""
from __future__ import annotations
from dataclasses import replace
from torch import nn
from .d8data import BAND
from . import d8crown, d8detour
from .packets import check


FAMILIES={'crown':d8crown,'detour':d8detour}


COUNTS=(0,1,2,4,8)


CHOICES={f'{n}_{k}_{t}' for k,v in FAMILIES.items() for t in v.CHOICES for n in COUNTS}


def limited(x,n):
    check(n in COUNTS and BAND==8,'Invalid observation count')
    a=x.low.clone()
    b=x.high.clone()
    a[:,:,:BAND-n]=0
    b[:,:,n:]=0
    return replace(x,low=a,high=b)


def prepare(x,cfg):
    d8crown.prepare(x,cfg)


def prepare_bank(bank,cfg):
    d8crown.prepare_bank(bank,cfg)


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        n,family,arm=cfg['arm'].split('_',2)
        self.n=int(n)
        self.body=FAMILIES[family].Model(cfg|dict(arm=arm))
        check(self.n in COUNTS,'Unsupported number of input planes')

    def objective(self,x,target):
        return self.body.objective(limited(x,self.n),target)

    def prepare_full(self,x):
        return self.body.prepare_full(limited(x,self.n))

    def forward(self,x):
        return self.body(limited(x,self.n))
