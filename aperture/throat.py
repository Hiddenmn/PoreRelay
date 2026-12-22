"""Autograd bridge for the variance-preserving aperture process."""
from __future__ import annotations
import numpy as np
import torch
from .retained import Lattice, law, newton, vjp, _scatter, _gather


class State(Lattice):
    def run(self,a,w,hyper,record):
        h=self.stop/self.resolution
        q,t=law(h,self.fit.up,*hyper)
        args=(a.ravel()[self.points],w.ravel()[self.points],q,t)
        b,u,tape=newton(self.fit,*args,learn=record)
        out=_scatter(*self.query,b,u,a.size)
        self.saved=(*args,tape)
        return out.reshape((3,*self.shape))

    def backward(self,v,hyper):
        db,df=_gather(*self.query,self.n,v.reshape((3,-1)))
        da,dw,dq,dt=vjp(self.fit,*self.saved,db,df)
        dx=np.zeros((2,*self.shape))
        dx[0].ravel()[self.points]=da
        dx[1].ravel()[self.points]=dw
        gamma,scale=hyper
        a,w,q,t,tape=self.saved
        parent=self.start/self.resolution
        dy=(dt-2.*scale*parent*t*dq)*t
        dr=np.dot(dy,np.log(np.maximum(self.start,1)/self.stop))
        ds=np.dot(dq,q)/scale
        return dx,np.asarray([dr,ds])


class Layer(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,hyper,desc,dry,observed,band,options):
        assert x.ndim==5 and x.size(1)==2
        d=desc.detach().float().contiguous().cpu().numpy()
        p=dry.detach().float().contiguous().cpu().numpy()
        z=observed.detach().contiguous().cpu().numpy()
        c=x.detach().float().contiguous().cpu().numpy().astype('f8')
        s=hyper.detach().cpu().numpy().astype('f8')
        assert s.shape==(len(c),2)
        ctx.hyper=s
        ctx.device=x.device
        ctx.h=[]
        learn=ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        out=[]
        for j in range(len(c)):
            h=State(d[j],p[j,0],z[j,0],band,**options)
            out.append(h.run(*c[j],s[j],learn))
            if learn:
                ctx.h.append(h)
        return torch.as_tensor(np.stack(out),device=x.device)

    @staticmethod
    def backward(ctx,dy):
        u=dy.detach().float().contiguous().cpu().numpy()
        v=[]
        a=[]
        for y,op,s in zip(u,ctx.h,ctx.hyper):
            dq,ds=op.backward(y,s)
            v.append(dq)
            a.append(ds)
        return (torch.as_tensor(np.stack(v),device=ctx.device,dtype=torch.float32),
                torch.as_tensor(np.stack(a),device=ctx.device,dtype=torch.float32),None,None,None,None,None)


def render(a,hyper,features,prior,obs,band,**opt):
    return Layer.apply(a,hyper,features,prior,obs,band,opt)


def verify():
    import scipy.ndimage as ndi
    from .envelope import describe
    from .retained import reference
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(17369)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for i in range(34):
            d=ndi.gaussian_filter(rng.random((9,12,12)),1.7).astype('f4')
            d[0,0,:]=0.
            if not i:
                d*=0.
            geo=describe(d)
            obs=rng.integers(0,8,d.shape,dtype='u1')
            obs[2:-2]=0
            h=State(geo,d,obs,2,iterations=i%5+1)
            a=rng.normal(size=d.shape)
            w=rng.uniform(.1,2.,d.shape)
            s=np.array([i*.25,rng.uniform(.1,1.)])
            v=rng.normal(size=(3,*d.shape))
            f=h.run(a,w,s,True)
            df,ds=h.backward(v,s)
            A,W,S=[torch.tensor(x,requires_grad=True) for x in (a,w,s)]
            current=torch.from_numpy(h.stop/3.)
            earlier=torch.from_numpy(h.start/3.)
            t=torch.where(earlier==0.,0.,torch.exp(S[0]*torch.log(earlier.clamp(min=.01)/current)))
            q=S[1]*(current-earlier*t*t)
            b,F=reference(h.fit,A.ravel()[h.points],W.ravel()[h.points],q,t)
            p,X,idx,size,left,right=h.query
            y=torch.zeros((3,d.size),dtype=torch.float64)
            y[0,:]=-5.
            y[0,p]=torch.from_numpy(X)@b
            y[1,p]=F[idx[p],0]*torch.from_numpy(left[p//size])
            y[2,p]=F[idx[p],1]*torch.from_numpy(right[p//size])
            val=y.reshape(f.shape)
            assert np.allclose(f,val.detach().numpy(),atol=1.e-6)
            loss=(torch.from_numpy(v)*val).sum()
            gradients=torch.autograd.grad(loss,(A,W,S))
            for out,ref in zip([*df,ds],gradients):
                assert np.allclose(out,ref.numpy(),atol=2.e-8)
        print('34 full-grid checks including attenuation, variance, unobserved data and zero support passed.')
