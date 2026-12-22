"""A geometry-matched contrast: preserve all marginal apertures and the
exact innovation law, remove only the separation of branches.

The resulting forest has one node per positive height.  All observed
and queried sites keep their own heights; B(i,j)=min(h_i,h_j)."""
from __future__ import annotations
import numpy as np
import torch
from .throat import State, Layer


class Chain(State):
    def __post_init__(self):
        super().__post_init__()
        self.collapse()

    def collapse(self):
        stop=np.unique(self.stop)[::-1].copy()
        if len(stop)==0:
            return
        rank=np.full(int(stop.max())+1,-1,dtype='i4')
        rank[stop]=np.arange(len(stop))
        cid=np.r_[rank[self.stop],-1].astype('i4')
        active,X,ids,area,lo,hi=self.query
        ids=cid[ids]
        self.query=(active,X,ids,area,lo,hi)
        self.n=len(stop)
        self.start=np.r_[stop[1:],0].astype('i4')
        self.stop=stop
        up=np.arange(1,len(stop)+1,dtype='i4')
        up[-1]=-1
        self.fit.up=up
        self.fit.node=ids[self.points]
        assert np.all(self.fit.node>=0) and np.all(ids[active]>=0)


class ChainLayer(Layer):
    @staticmethod
    def forward(ctx,x,hyper,desc,dry,observed,band,options):
        assert x.ndim==5 and x.size(1)==2
        def arr(q):
            return q.detach().float().contiguous().cpu().numpy()
        d,p,z=arr(desc),arr(dry),arr(observed)
        c=arr(x).astype('f8')
        s=arr(hyper).astype('f8')
        assert s.shape==(len(c),2)
        ctx.hyper=s
        ctx.device=x.device
        ctx.h=[]
        learn=ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        out=[]
        for j in range(len(c)):
            h=Chain(d[j],p[j,0],z[j,0],band,**options)
            out.append(h.run(*c[j],s[j],learn))
            if learn:
                ctx.h.append(h)
        return torch.as_tensor(np.stack(out),device=x.device)


def render(a,hyper,features,prior,obs,band,**opt):
    return ChainLayer.apply(a,hyper,features,prior,obs,band,opt)


def verify():
    from .envelope import describe
    from .retained import law
    from .branch import tree
    from .exposure import levels
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng(482958)
    for i in range(39):
        vol=gaussian_filter(rng.random((6,9,8)),.8).astype('f4')
        if i==0:
            vol[:]=0
        vol[0,0,:]=0
        obs=rng.integers(0,8,size=vol.shape)
        obs[2:-2]=0
        f=describe(vol)
        plan=Chain(f,vol,obs,2)
        e=plan.query[2]
        hs=np.r_[plan.stop,0][e].reshape(vol.shape)
        assert np.array_equal(hs,levels(f))
        assert len(np.unique(hs[hs>0]))==len(plan.stop)
        a=plan.stop/3.
        s=.31
        g=i/9.
        q,t=law(a,plan.fit.up,g,s)
        if len(q):
            A=np.eye(len(a))
            j=np.arange(len(a)-1)
            A[j,j+1]=-t[j]
            B=np.linalg.inv(A)
            C=(B*q[None])@B.T
            h=np.minimum.outer(a,a)
            assert np.allclose(C,s*h*(h*h/np.outer(a,a))**g,atol=1.e-10)
        X=torch.from_numpy(rng.uniform(.2,1.,(1,2,*vol.shape)).astype('f4')).requires_grad_(True)
        S=torch.tensor([[.9,.25]],requires_grad=True)
        def run(x,y):
            return render(x,y,torch.from_numpy(f)[None],torch.from_numpy(vol)[None,None],
                          torch.from_numpy(obs)[None,None],2)
        v=torch.from_numpy(rng.normal(size=(1,3,*vol.shape)).astype('f4'))
        y=(run(X,S)*v).sum()
        y.backward()
        assert torch.isfinite(X.grad).all() and torch.isfinite(S.grad).all()
        if i<15:
            p=X.detach()
            t0=S.detach()
            dx=torch.from_numpy(rng.normal(size=X.shape).astype('f4'))
            ds=torch.from_numpy(rng.uniform(-.5,.5,S.shape).astype('f4'))
            h0=.002
            a0=run(p+dx*h0,t0+ds*h0)
            a1=run(p-dx*h0,t0-ds*h0)
            fd=((a0-a1)*v).sum()/(2*h0)
            an=(X.grad*dx).sum()+(S.grad*ds).sum()
            assert torch.allclose(an,fd,atol=.003,rtol=.002),(an,fd)
    print('39 marginal and analytic covariance checks; 15 directional derivative tests.')
