"""Label availability at inference; fixed weights and the same registered dry field."""
from __future__ import annotations
import numpy as np
import torch
from .d8span import limited
from .d8pilot import conditioned_prediction
from .airfit import prepare,OPTIONS
from .cohort import ZONE

FULL='crown.p2r10_full'
ARMS=('arch.dynds','arch.dynds_dry',FULL)
KEEP=(1,4)
SHORT={n:f'span.{n}_'+FULL.replace('.','_') for n in KEEP}


@torch.inference_mode()
def infer(network,x,cfg,n):
    """Blank outer band slots before *any* features have been computed."""
    if cfg['arm'] not in ARMS or n not in KEEP or x.gap!=32 or x.other is not None:
        raise ValueError('Only fresh g32 samples and original eight-plane fits may be used')
    if tuple(x.low.shape)!=(1,1,8,352,352) or x.low.shape!=x.high.shape:
        raise ValueError('Keep the eight original band slots at either end')
    u=limited(x,n)
    if u.dry is not x.dry or u.low[:,:,:8-n].any() or u.high[:,:,n:].any():
        raise ValueError('Incorrect mask')
    if not torch.equal(u.low[:,:,-n:],x.low[:,:,-n:]) or not torch.equal(u.high[:,:,:n],x.high[:,:,:n]):
        raise ValueError('Invalid inner planes')
    v=conditioned_prediction(network.eval(),prepare(u,cfg),dict(OPTIONS,amp=x.low.is_cuda))
    a=np.ascontiguousarray(v['oil'][ZONE],dtype='f2')
    if not (a.shape==(32,320,320) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1):
        raise ValueError('Invalid thinned field')
    return a


def summarize(frame,original):
    """All changes share depth, training seed and network with the eight-plane row."""
    import pandas as pd
    regular=original[(original.gap==32)&(original.trial=='primary')]
    main=regular[regular.arm.isin(ARMS)].copy()
    cols=['key','target','arm','seed','true','positive','hit','union','oil','centre','ap']
    keep=cols+['planes','trained']
    rows=[main[cols].assign(planes=8,trained=8),frame[cols+['planes']].assign(trained=8)]
    for n,arm in SHORT.items():
        a=regular[regular.arm==arm]
        rows.append(a[cols].assign(arm=FULL,planes=n,trained=n))
    tab=pd.concat(rows,ignore_index=True)[keep]
    ix=['key','target','arm','seed']
    keys=['arm','planes','trained']
    assert set(zip(frame.arm,frame.planes))=={(a,n) for a in ARMS for n in KEEP}
    assert (tab.true+tab.positive-tab.hit==tab.union).all() and (tab.union>0).all()
    assert np.allclose(tab.oil,100*tab.hit/tab.union,atol=1e-8,rtol=1e-10)
    assert not tab.duplicated(ix+['planes','trained']).any()
    baseline=main[ix+['oil','true']].rename(columns={'oil':'full','true':'nref'})
    matches=tab.merge(baseline,on=ix,how='inner',validate='many_to_one')
    assert len(matches)==len(tab)==(len(ARMS)*3+2)*len(main.seed.unique())*len(main.key.unique())
    assert (matches.true==matches.nref).all() and matches.target.nunique()==2
    matches['change']=matches.oil-matches.full
    core=matches.groupby(keys+['target','seed'])[['oil','centre','ap','change']].mean()
    equal=core.groupby(level=keys+['seed']).mean()
    return pd.concat([core.groupby(level=keys+['target']).mean().reset_index(),
                      equal.groupby(level=keys).mean().reset_index().assign(target='macro')],ignore_index=True)
