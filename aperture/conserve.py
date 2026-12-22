"""Preserve the predicted oil measure on every dry superlevel component.

Because a component is a disjoint union of its own stratum and its children,
the nested constraints are exactly equivalent to disjoint stratum constraints.
Area is measured in the current input crop. No reference oil counts are used.
"""
from numba import njit
import numpy as np
import torch
from .branch import tree
from .exposure import levels
from .aliasing import first
from .arrival import fronts

@njit(cache=True)
def group_csr(idx):
    n=idx.max()+1
    offsets=np.zeros(n+1,np.int64)
    for j in idx:
        if j>=0:offsets[j+1]+=1
    for i in range(n):
        offsets[i+1]+=offsets[i]
    items=np.empty(offsets[-1],np.int64)
    heads=offsets.copy()
    for i in range(len(idx)):
        j=idx[i]
        if j>=0:
            items[heads[j]]=i
            heads[j]+=1
    return offsets,items

@njit(cache=True)
def tilt(z,t,offsets,items):
    y=z.copy()
    residual=0.
    for i in range(len(offsets)-1):
        b,e=offsets[i],offsets[i+1]
        if e<=b+1:
            continue
        goal=0.
        lo=np.inf
        hi=-np.inf
        for a in range(b,e):
            j=items[a]
            goal+=1./(1.+np.exp(-z[j]))
            lo=min(lo,-t[j])
            hi=max(hi,-t[j])
        if lo==hi:continue
        u=(lo+hi)*.5
        for k in range(42):
            r=-goal
            h=0.
            for a in range(b,e):
                j=items[a]
                p=1./(1.+np.exp(-(z[j]+t[j]+u)))
                r+=p
                h+=p*(1.-p)
            if abs(r)<1.e-12*(e-b):
                break
            if r<0.:
                lo=u
            else:
                hi=u
            v=u-r/max(h,1.e-16)
            u=v if lo<v<hi else (lo+hi)*.5
        residual=max(residual,abs(r)/(e-b))
        for a in range(b,e):
            j=items[a]
            y[j]=z[j]+t[j]+u
    return y,residual

@njit(cache=True)
def backward(z,y,offsets,items,v):
    dz=v.copy()
    dt=np.zeros_like(v)
    for i in range(len(offsets)-1):
        b,e=offsets[i],offsets[i+1]
        if e<=b+1:continue
        total=0.
        h=0.
        for a in range(b,e):
            j=items[a]
            p=1./(1.+np.exp(-y[j]))
            total+=v[j]
            h+=p*(1.-p)
        coefficient=total/max(h,1.e-16)
        for a in range(b,e):
            j=items[a]
            p=1./(1.+np.exp(-y[j]))
            q=1./(1.+np.exp(-z[j]))
            dt[j]=v[j]-p*(1.-p)*coefficient
            dz[j]=dt[j]+q*(1.-q)*coefficient
    return dz,dt

class Redistribute(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,delta,labels):
        assert z.shape==delta.shape==labels.shape
        ctx.dev=z.device
        ctx.shape=z.shape
        ctx.dtype=z.dtype
        a=z.detach().cpu().numpy().ravel().astype('f8')
        b=delta.detach().cpu().numpy().ravel().astype('f8')
        idx=labels.detach().cpu().numpy().ravel().astype('i8')
        block=group_csr(idx)
        y,err=tilt(a,b,*block)
        if not (err<2.e-10 and np.isfinite(y).all()):
            raise ArithmeticError('Divergent projection')
        ctx.cache=(a,y,*block)
        return torch.as_tensor(y,dtype=z.dtype,device=z.device).reshape_as(z)

    @staticmethod
    def backward(ctx,g):
        v=g.detach().double().cpu().numpy().ravel()
        return *(torch.as_tensor(a,dtype=ctx.dtype,device=ctx.dev).reshape(ctx.shape)
                 for a in backward(*ctx.cache,v)),None

def strata(x,mask,partition='tree'):
    obs=x.observed()[:,0].cpu().numpy()
    geo=x.other[:,:5].detach().float().contiguous().cpu().numpy()
    blocks=[]
    off=0
    band=x.low.size(2)
    for r,ids in zip(geo,obs):
        if partition in ('whole','slice'):
            ix=np.zeros_like(ids[band:-band],dtype='i4')
            if partition=='slice':
                ix+=np.arange(x.gap,dtype='i4')[:,None,None]
            ix[r[0,band:-band]<=0]=-1
        else:
            lv=levels(r)
            if partition=='size':
                ix=lv[band:-band].astype('i4')-1
            else:
                T=tree(lv)
                ix=T.node[band:-band].copy()
                if partition=='parent':
                    which=(T.node>=0)&(ids>0)
                    key=first(T.parent,T.node[which])
                    ix[ix>=0]=key[ix[ix>=0]]
        ix[ix>=0]+=off
        off=max(off,int(ix.max())+1)
        blocks.append(ix)
    labels=torch.from_numpy(np.stack(blocks))[:,None]
    return labels.masked_fill(x.cut(mask).cpu(),-1)

def ratio(x,correction,exponent=.35,eps=.5):
    # Both phases traverse the same metric, and common path segments
    # enter both arrival times. The response is antisymmetric under a phase swap.
    _,R,_,_,I=x.other[:,:5].float().chunk(5,1)
    h=x.cut((R+I)*.5).clamp_max(16.)
    c=torch.exp(-exponent*h+correction)
    d=fronts(x,c.expand(-1,2,-1,-1,-1))
    o,w=d.chunk(2,1)
    good=torch.isfinite(o)&torch.isfinite(w)
    a=(torch.where(good,w,0.)+eps).log()-(torch.where(good,o,0.)+eps).log()
    a=torch.where(torch.isfinite(w)&~torch.isfinite(o),-3.,a)
    a=torch.where(torch.isfinite(o)&~torch.isfinite(w),3.,a)
    return a.clamp(-3.,3.)

def check():
    from scipy.ndimage import label
    torch.manual_seed(20)
    rng=np.random.default_rng(7113)
    for k in range(12):
        h=rng.integers(0,2+k%5,(4,5,6))
        h[:,:,0]=0
        T=tree(h)
        z=rng.normal(size=h.shape)
        delta=rng.uniform(-5.,5.,size=h.shape)
        zt,dt=[torch.from_numpy(u).requires_grad_(True) for u in [z,delta]]
        u=torch.from_numpy(T.node)
        y=Redistribute.apply(zt,dt,u)
        p=zt.sigmoid().detach().numpy()
        q=y.sigmoid().detach().numpy()
        for th in range(1,int(h.max())+1):
            ids,n=label(h>=th)
            a,b=[np.bincount(ids.ravel(),m.ravel())[1:] for m in [p,q]]
            np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-9)
        if k<2:
            assert torch.autograd.gradcheck(Redistribute.apply,(zt,dt,u))
        if k==0:
            z0=zt.detach().requires_grad_(True)
            d0=(dt.detach()*0.).requires_grad_(True)
            assert torch.autograd.gradcheck(Redistribute.apply,(z0,d0,u))
    print('Conservation at every connected superlevel (12 random grids); adjoints OK.')
