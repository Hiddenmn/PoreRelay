"""Size-of-context interventions on a fitted 3D reconstruction network.

Model parameters and dry descriptors stay fixed. Construct a fresh observational
input before every call. No reference in the gap is accepted by this function.
"""
from __future__ import annotations
import numpy as np
import torch
from .d8data import infer
from .airfit import prepare,OPTIONS
from .cohort import ZONE

MAIN='crown.p2r10_full'
NAMES=('arch.dynds','arch.dynds_dry','crown.p2r10_local',MAIN)
TREATMENTS=[(a,'whole') for a in NAMES]+[(MAIN,'within')]

@torch.inference_mode()
def alternative(network,x,cfg,mode):
    """Return the single saved binary16 volume, not a tuned cutoff."""
    if (cfg['arm'],mode) not in TREATMENTS or x.gap!=32 or x.other is not None:
        raise ValueError('Unexpected intervention or pre-computed features')
    if tuple(x.low.shape)!=(1,1,8,352,352) or x.low.shape!=x.high.shape:
        raise ValueError('The two bands each need the eight measured planes')
    opts=dict(OPTIONS,amp=x.low.is_cuda)
    network.eval()
    x=prepare(x,cfg)
    if mode=='whole':
        opts.update(edge=352,stride=352)
        if hasattr(network,'prepare_full'):
            x=network.prepare_full(x)
    elif mode=='within':
        # Leaving out prepare_full causes the solver and sensors to execute
        # during each tile call, exactly as they do inside a training crop.
        if x.other.size(1)!=5: raise ValueError('Dry descriptors needed')
    volume=infer(network,x,**opts)['oil']
    p=np.ascontiguousarray(volume[ZONE],dtype=np.float16)
    if not (p.shape==(32,320,320) and np.isfinite(p).all() and p.min()>=0. and p.max()<=1.):
        raise ValueError('Bad conditional field')
    return p


def summarized(frame,original):
    import pandas as pd
    g=original
    base=g[(g.gap==32)&(g.trial=='primary')&g.arm.isin(NAMES)]
    tab=pd.concat([frame,base.assign(mode='default')],ignore_index=True)
    key=['key','seed','arm']
    assert not tab.duplicated(key+['mode']).any()
    assert (tab.true+tab.positive-tab.hit==tab.union).all()
    assert np.allclose(tab.oil,100*tab.hit/tab.union,rtol=1e-10,equal_nan=False)
    nfit=len(tab.seed.unique())
    ndepth=len(tab.key.unique())
    assert set(zip(tab.arm,tab['mode']))==set(TREATMENTS)|{(k,'default') for k in NAMES}
    assert len(tab)==(len(NAMES)+len(TREATMENTS))*nfit*ndepth
    matched=tab.merge(base[key+['oil','centre']],on=key,suffixes=('','_usual'),validate='many_to_one')
    assert len(matched)==len(tab)
    matched['change']=matched.oil-matched.oil_usual
    m=matched.groupby(['arm','mode','seed','target'])[['oil','centre','ap','change']].mean()
    bycore=m.groupby(level=['arm','mode','target']).mean().reset_index()
    equal=m.groupby(level=['arm','mode','seed']).mean()
    total=equal.groupby(level=['arm','mode']).mean().reset_index().assign(target='macro')
    return pd.concat([bycore,total],ignore_index=True)
