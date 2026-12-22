"""Common model settings."""
from __future__ import annotations
from .d8study import resolve
from .d8learn import DEFAULTS


BASE=DEFAULTS|dict(tile=56,turn=True,steps=1400,lr=.001)


OPTIONS=dict(edge=128,stride=80,batch=1,tta=[0])


def config(arm,seed=42,setting='air',**changes):
    _,tag,dry,m=resolve(arm)
    return BASE|changes|dict(seed=seed,arm=arm,reference=setting if dry else 'free')


def prepare(x,cfg):
    m=resolve(cfg['arm'])[-1]
    if m and hasattr(m,'prepare'):
        m.prepare(x,cfg)
    return x
