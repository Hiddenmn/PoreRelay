"""A tree-structured projection with a finite allowance for changing each budget.

minimize KL(q||sigma(z)) - <g,q> + sum_v [sum_{i in C_v}(q_i-p_i)]² / (2*c_v)
where the C_v are all superlevel components in the aperture tree and p=sigma(z).
In a component potential basis, each Newton solve and the implicit backward
pass require just two linear passes over the tree. No dense incidence matrix.
"""
from numba import njit
import numpy as np
import torch
from .branch import tree
from .exposure import levels

@njit(cache=True)
def bar(a):
    return 1./(1.+np.exp(-a))

@njit(cache=True)
def system(r,b,parent,c):
    # Diagonal data + D^T diag(c) D, D forms potential differences to parent.
    # Keep positive pivot remainders instead of subtracting near-equal terms.
    n=len(c)
    d=r.copy()
    f=b.copy()
    for i in range(n):
        p=parent[i]
        t=c[i]/(d[i]+c[i])
        if p>=0:
            d[p]+=t*d[i]
            f[p]+=t*f[i]
    u=np.empty_like(f)
    for i in range(n-1,-1,-1):
        k=parent[i]
        above=0. if k<0 else u[k]
        u[i]=(f[i]+c[i]*above)/(d[i]+c[i])
    return u

@njit(cache=True)
def diff(u,parent):
    out=u.copy()
    for i,p in enumerate(parent):
        if p>=0:out[i]-=u[p]
    return out

@njit(cache=True)
def project_core(z,g,s,parent,c):
    n=len(parent)
    m=np.zeros(n,np.float64)
    v=np.zeros(n,np.float64)
    t=np.zeros(n,np.float64)
    p=np.empty_like(z)
    norm=np.ones(n,np.float64)
    for i,k in enumerate(s):
        p[i]=bar(z[i])
        if k>=0:
            m[k]+=p[i]
            norm[k]+=1
    y=z.copy()
    for j in range(50):
        r=m.copy()
        h=np.zeros(n,np.float64)
        for i,k in enumerate(s):
            if k>=0:
                y[i]=z[i]+g[i]+v[k]
                q=bar(y[i])
                r[k]-=q
                h[k]+=q*(1.-q)
        u=diff(v,parent)
        for k,a in enumerate(parent):
            r[k]-=c[k]*u[k]
            if a>=0:r[a]+=c[k]*u[k]
        err=0.
        for k in range(n):
            err=max(err,abs(r[k])/norm[k])
        if err<=1.e-11 or j==49:
            break
        t=system(h,r,parent,c)
        peak=2.
        for k in range(n):peak=max(peak,abs(t[k]))
        v+=2./peak*t
    return y,p,h,u,j,err

@njit(cache=True)
def back_core(p,y,h,u,s,parent,c,dy):
    a=np.zeros_like(h)
    for i,k in enumerate(s):
        if k>=0:a[k]+=dy[i]
    b=system(h,a,parent,c)
    dc=-diff(b,parent)*u
    dz=dy.copy()
    dg=np.zeros_like(dy)
    for i,k in enumerate(s):
        if k>=0:
            q=bar(y[i])
            dg[i]=dy[i]-q*(1.-q)*b[k]
            dz[i]=dg[i]+p[i]*(1.-p[i])*b[k]
    return dz,dg,dc

class Flex(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,g,s,parent,c):
        assert z.shape==g.shape==s.shape
        vals=lambda t:t.detach().cpu().contiguous().numpy().ravel()
        a,b,d=(vals(t).astype('f8') for t in [z,g,c])
        j,p=(vals(t).astype('i4') for t in [s,parent])
        assert len(p)==len(d) and (d>0).all() and np.isfinite(d).all()
        assert np.all((p<0)|(p>np.arange(len(p)))) and (not p.size or p.max()<p.size)
        assert j.max()<len(d)
        y,base,h,u,steps,err=project_core(a,b,j,p,d)
        if not (np.isfinite(y).all() and err<2.e-9):
            raise ArithmeticError((err,steps,len(p)))
        ctx.cache=(base,y,h,u,j,p,d)
        ctx.opts=[(t.device,t.dtype,t.shape) for t in [z,g,c]]
        return torch.as_tensor(y,device=z.device,dtype=z.dtype).view_as(z)
    @staticmethod
    def backward(ctx,dy):
        vals=back_core(*ctx.cache,dy.detach().double().cpu().contiguous().numpy().ravel())
        z,g,c=[torch.as_tensor(t,device=dev,dtype=dtype).reshape(shape)
               for t,(dev,dtype,shape) in zip(vals,ctx.opts)]
        return z,g,None,None,c

@njit(cache=True)
def population(node,parents):
    n=np.zeros(len(parents),np.float64)
    for j in node.ravel():
        if j>=0:n[j]+=1.
    for j,a in enumerate(parents):
        if a>=0:n[a]+=n[j]
    return n

def layout(x,mask,style='depth'):
    fields=x.other[:,:5].float().contiguous().detach().cpu().numpy()
    labels=x.observed()[:,0].cpu().numpy()
    reject=x.cut(mask)[:,0].cpu().numpy()
    span=x.low.size(2)
    maps,parents,budget=[],[],[]
    offset=0
    for f,y,drop in zip(fields,labels,reject):
        t=tree(levels(f))
        s=t.node[span:-span].copy()
        s[drop]=-1
        known=np.where(y>=2,t.node,-1)
        n=population(s,t.parent)
        e=population(known,t.parent)
        h=t.level-np.where(t.parent>=0,t.level[t.parent],0)
        assert (h>0).all()
        scale=(n+1.)/h
        if style=='observed':
            scale*=(n+2.*e+16.)/(2.*e+16.)
        elif style=='constant':
            scale=n+1.
        elif style!='depth':
            raise ValueError(style)
        maps.append(np.where(s>=0,s+offset,-1))
        parents.append(np.where(t.parent>=0,t.parent+offset,-1))
        budget.append(scale)
        offset+=len(t)
    return (torch.from_numpy(np.stack(maps))[:,None],torch.from_numpy(np.concatenate(parents)),
            torch.from_numpy(np.concatenate(budget)).to(x.dry.device))

def test():
    from .conserve import Redistribute
    torch.manual_seed(636204)
    rng=np.random.default_rng(44)
    for it in range(12):
        a=rng.integers(0,1+it%6,(3,3,4))
        t=tree(a)
        s=t.node.ravel().copy()
        par=t.parent
        tab=torch.as_tensor(s)
        n=len(t)
        pt=torch.as_tensor(par)
        z=torch.randn(len(s),dtype=torch.double,requires_grad=True)
        g=torch.randn_like(z,requires_grad=True)
        c=(torch.rand(len(t),dtype=torch.double)+.01).requires_grad_(True)
        y=Flex.apply(z,g,tab,pt,c)
        M=np.zeros((n,len(s)))
        for j in range(len(s)):
            i=s[j]
            while i>=0:
                M[i,j]=1
                i=par[i]
        S=torch.as_tensor(M)
        delta=y.sigmoid()-z.sigmoid()
        residual=(y-z)-g*(tab>=0)+S.T@((S@delta)/c)
        assert float(residual.detach().abs().max())<1.e-8
        hard=Redistribute.apply(z,g,tab)
        lim=Flex.apply(z,g,tab,pt,c*1.e-10)
        free=Flex.apply(z,g,tab,pt,c*1.e6)
        assert float((lim-hard).abs().detach().max())<1.e-6
        assert float((free-z-g*(tab>=0)).abs().detach().max())<1.e-3
        if it<5:
            assert torch.autograd.gradcheck(Flex.apply,(z,g,tab,pt,c))
    print('12 dense primal checks, exact and free limits, 5 complete VJP checks passed.')
