"""Dry descriptors for convolutional comparisons."""
from __future__ import annotations
import torch
from .envelope import cached


def prepare_bank(bank,cfg):
    for k,d in bank.dry.items():
        bank.other[k]=torch.as_tensor(cached(d.cpu().numpy()),device=d.device)


def prepare(x,cfg):
    assert len(x.dry)==1
    h=cached(x.dry[0,0].cpu().numpy())
    x.other=torch.as_tensor(h,device=x.dry.device)[None]
