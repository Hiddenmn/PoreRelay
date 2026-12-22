"""Paired training procedure."""
from __future__ import annotations
import time
import numpy as np
import torch
from .packets import check
from .d8data import GAPS
from .volumes import optimization


DEFAULTS=dict(width=16,seed=42,steps=900,batch=2,tile=64,gaps=list(GAPS),turn=False,lr=.0015,decay=.0001)


def train_loop(net,bank,draws,cfg,device='cuda',hook=None):
    net=net.to(device,memory_format=torch.channels_last_3d).train()
    opt,sched=optimization(net,cfg['lr'],cfg['decay'],cfg['steps'])
    losses=[]
    trace=[]
    t0=time.perf_counter()
    for i,d in enumerate(draws,1):
        x,y=bank.batch(d,cfg['tile'])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
            error=net.objective(x,y)
        error.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        sched.step()
        losses.append(torch.stack((error.detach(),gn.detach())))
        if i%200==0 or i==len(draws):
            ll=torch.stack(losses).cpu().numpy()
            check(np.isfinite(ll).all(),'Unstable training loss')
            trace.append(dict(step=i,loss=ll[:,0].mean(),max_norm=ll[:,1].max(),seconds=time.perf_counter()-t0))
            losses.clear()
        if hook is not None:
            hook(net,i)
    return trace
