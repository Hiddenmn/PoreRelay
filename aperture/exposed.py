"""Collapse unmeasured strata before computing the constrained response.

A component can constrain total oil only if it contains a measured fluid
voxel on each side. Uncovered roots are pooled into a single residual group.
"""
from .branch import tree
from .exposure import levels
import numpy as np
import torch
from numba import njit

@njit(cache=True)
def representatives(par,marks):
    n=len(par)
    ticks=marks.copy()
    for i,p in enumerate(par):
        if p>=0:
            ticks[p]|=ticks[i]
    code=np.full(n+1,n,np.int32)
    for i in range(n-1,-1,-1):
        code[i]=i if ticks[i]==3 else code[par[i]]
    return code[:n],ticks==3

def routing(T,ids,b):
    ticks=np.zeros(len(T),np.uint8)
    for code,side in [(1,slice(0,b)),(2,slice(-b,None))]:
        ix=T.node[side]
        use=np.unique(ix[(ix>=0)&(ids[side]>=2)])
        ticks[use]|=code
    return representatives(T.parent,ticks)

def strata(x,mask):
    obs=x.observed()[:,0].cpu().numpy()
    plane=x.low.size(2)
    geo=x.other[:,:5].detach().float().contiguous().cpu().numpy()
    order=0
    indices=[]
    for r,ids in zip(geo,obs):
        T=tree(levels(r))
        relabel,_=routing(T,ids,plane)
        ix=T.node[plane:-plane].copy()
        ok=ix>=0
        ix[ok]=relabel[ix[ok]]+order
        order=max(order,int(ix.max())+1)
        indices.append(ix)
    blocks=torch.from_numpy(np.stack(indices))[:,None]
    return blocks.masked_fill(x.cut(mask).cpu(),-1)

def check():
    from .conserve import Redistribute
    from scipy.ndimage import label
    for j in range(15):
        rng=np.random.default_rng(j)
        lv=rng.integers(0,4+j%6,(10,6,7))
        T=tree(lv)
        obs=np.zeros_like(lv)
        obs[0]=rng.integers(1,4,lv[0].shape)
        obs[-1]=rng.integers(1,4,lv[-1].shape)
        remap,visible=routing(T,obs,1)
        ix=T.node.copy()
        ok=ix>=0
        ix[ok]=remap[ix[ok]]
        ix[[0,-1]]=-1
        z,r=[torch.tensor(rng.normal(size=ix.shape)) for _ in range(2)]
        v=Redistribute.apply(z,r,torch.tensor(ix))
        drift=(v.sigmoid()-z.sigmoid()).numpy()
        assert abs(drift.sum())<1.e-8
        for t in range(1,lv.max()+1):
            labels,n=label(lv>=t)
            for k in range(1,n+1):
                a=labels==k
                if all(np.any(a[jj]&(obs[jj]>=2)) for jj in (0,-1)):
                    assert abs(drift[a].sum())<1.e-8
    print('Boundary-anchored hierarchy agrees with 15 component-wise checks.')
