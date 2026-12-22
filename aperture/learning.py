"""Two sensitivity checks for the learning procedure, separate from the primary table."""
from __future__ import annotations
import numpy as np
import torch
from .airfit import config
from .d8data import Sample,transfer
from .d8study import new
from .envelope import describe
from .volumes import runtime

STOP='crown.p2r10_nograd'
FULL='crown.p2r10_full'
DYN=('arch.dynds','arch.dynds_dry')
BUDGET={a:4200 for a in DYN}|{STOP:1400}
PARENT={a:a for a in DYN}|{STOP:FULL}


def paths():
    """Turning off the gradient leaves the forward operator and the decoder gradient unchanged."""
    runtime(83456)
    z,y,x=np.indices((32,32,32))
    a=(y-12)**2+(x-9)**2
    b=(y-17)**2+(x-21)**2
    pore=(a<49)|(b<70)|((y>=12)&(y<=16)&(x>=9)&(x<=21)&(z>=11)&(z<=22))
    oil=(a<36+4*(z<8))|((b<56)&(z>=22))|((b<16)&(z<=6))
    ids=np.where(pore,np.where(oil,3,2),1).astype(np.uint8)
    def t(q):return transfer(q,'cpu')
    u=pore.astype('f4')
    v=Sample(t(ids[:8]),t(ids[-8:]),16,t(u),torch.from_numpy(describe(u))[None])
    target=t(ids[8:-8])
    reference=new(config(FULL))
    disabled=new(config(STOP))
    disabled.load_state_dict(reference.state_dict())
    record=[]
    for net in [reference,disabled]:
        with torch.no_grad():
            outputs=net(v)
        l=net.objective(v,target)
        l.backward()
        record.append((outputs,l.detach()))
        for p in (net.weights[-1].weight,net.sensor[-1].weight,net.body.out.weight):
            assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    for k,r in record[0][0].items():
        torch.testing.assert_close(r,record[1][0][k],rtol=0.,atol=0.)
    torch.testing.assert_close(record[0][1],record[1][1],rtol=0.,atol=0.)
    for a,b in zip(reference.body.parameters(),disabled.body.parameters(),strict=True):
        torch.testing.assert_close(a.grad,b.grad,rtol=0.,atol=0.)
    assert torch.all(reference.shape.grad.abs()>1.e-10) and disabled.shape.grad is None
    d=[]
    for name in ('sensor','weights'):
        r,s=[getattr(n,name)[-1].weight.grad for n in (reference,disabled)]
        d.append(float((r-s).norm()))
    assert min(d)>1.e-10
    return dict(loss=float(record[0][1]),coupling=reference.shape.grad.tolist(),changes=d)


def compare(more,raw):
    """Mean case scores, with pairing by target, depth and source seed."""
    import pandas as pd
    base=raw[(raw.gap==32)&(raw.trial=='primary')&raw.arm.isin(PARENT.values())].copy()
    assert set(more.arm)==set(BUDGET) and set(base.arm)==set(PARENT.values())
    assert len(more)==len(base)
    assert set(base.target)=={'BC','WF'} and set(more.seed)==set(base.seed)
    assert (more.source!=more.target).all()
    assert (more.true+more.positive-more.hit==more.union).all()
    assert np.allclose(100*more.hit/more.union,more.oil,rtol=1.e-11)
    assert (more.steps==more.arm.map(BUDGET)).all()
    base['steps']=1400
    names=['key','target','seed','arm','steps','true','oil','centre','ap']
    both=pd.concat([base[names],more[names]],ignore_index=True)
    sizes=both[['key','seed','target','true']].drop_duplicates()
    n=base.seed.nunique()
    assert len(sizes)==n*base.key.nunique()
    assert not both.duplicated(names[:5]).any()
    assert np.isfinite(both[['oil','centre','ap']]).all().all()
    index=['arm','steps','target','seed']
    stats=both.groupby(index)[['oil','centre','ap']].mean().reset_index()
    assert len(stats)==12*n
    mean=stats.groupby(['arm','steps','seed'])[['oil','centre','ap']].mean().reset_index()
    out=[]
    def score(t,arm,step=1400):
        tt=mean if t=='macro' else stats[stats.target==t]
        subset=tt[(tt.arm==arm)&(tt.steps==step)].set_index('seed').sort_index()
        assert len(subset)==n
        return subset
    for t in ('BC','WF','macro'):
        main=score(t,FULL).oil
        for a,d in list(zip(PARENT.values(),[1400]*3))+list(BUDGET.items()):
            s=score(t,a,d)
            delta=s.oil-score(t,PARENT.get(a,a)).oil
            z=s.oil-main
            assert len(delta)==n and z.notna().all() and delta.notna().all()
            out.append(dict(target=t,arm=a,steps=d,oil=s.oil.mean(),centre=s.centre.mean(),ap=s.ap.mean(),
                    change=delta.mean(),higher=int((delta>0).sum()),tree_diff=z.mean(),nrun=n,
                    tree_higher=int((z<0).sum()),oil_sd=s.oil.std()))
    return pd.DataFrame(out)
