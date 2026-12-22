"""A five-statistic intercept fit with at most two weights per site."""
import torch
import numpy as np
from numba import njit

@njit(cache=True)
def slots(t):
    j=max(0,min(4,int(t)))
    a=max(0.,1.-abs(t-j))
    b=max(0.,1.-abs(t-j-1.)) if j<4 else 0.
    return j,min(j+1,4),a,b

@njit(cache=True)
def bands(t,obs):
    n=np.zeros(5)
    o=np.zeros(5)
    for i,x in enumerate(t):
        if obs[i]==0 or x<0:continue
        j,k,a,b=slots(x)
        n[j]+=a
        n[k]+=b
        if obs[i]>=3:
            o[j]+=a
            o[k]+=b
    return (o+1.)/(n+2.),.8*n/(n+64.)

@njit(cache=True)
def solve(z,t,target,trust):
    use=np.where(t>=0.)[0]
    idx=np.empty((len(use),2),np.int32)
    w=np.empty((len(use),2))
    n=np.zeros(5)
    prior=np.zeros_like(n)
    gradient=np.empty(len(use))
    response=np.empty(len(use))
    y=z.copy()
    for i,m in enumerate(use):
        j,k,a,b=slots(t[m])
        idx[i,0]=j
        idx[i,1]=k
        w[i,0]=a
        w[i,1]=b
        p=1./(1.+np.exp(-z[m]))
        n[j]+=a
        n[k]+=b
        prior[j]+=a*p
        prior[k]+=b*p
        gradient[i]=p*(1.-p)
    moment=prior+trust*(target*n-prior)
    D=.25+.015*n
    v=np.zeros(5)
    for step in range(20):
        H=np.diag(D)
        r=v*D-moment
        for i,m in enumerate(use):
            j,k=idx[i,0],idx[i,1]
            a,b=w[i,0],w[i,1]
            y[m]=z[m]+a*v[j]+b*v[k]
            q=1./(1.+np.exp(-y[m]))
            slope=q*(1.-q)
            response[i]=slope
            r[j]+=a*q
            r[k]+=b*q
            H[j,j]+=a*a*slope
            H[j,k]+=a*b*slope
            H[k,j]+=a*b*slope
            H[k,k]+=b*b*slope
        if np.max(np.abs(r)/(n+1.))<1.e-10:
            return y,(use,idx,w,gradient,response,H,trust)
        dv=np.linalg.solve(H,r)
        v-=dv/max(1.,.5*np.max(np.abs(dv)))
    raise ArithmeticError('Moment solve failed')

@njit(cache=True)
def reverse(g,use,idx,w,gradient,response,H,trust):
    v=np.zeros(5)
    for i,m in enumerate(use):
        v[idx[i,0]]+=w[i,0]*g[m]
        v[idx[i,1]]+=w[i,1]*g[m]
    r=np.linalg.solve(H,v)
    u=(1.-trust)*r
    dz=g.copy()
    for i,m in enumerate(use):
        j,k=idx[i,0],idx[i,1]
        a,b=w[i,0],w[i,1]
        dz[m]+=gradient[i]*(a*u[j]+b*u[k])-response[i]*(a*r[j]+b*r[k])
    return dz

class Intercept(torch.autograd.Function):
    @staticmethod
    def forward(ctx,logit,mark,obs,b):
        ctx.tapes=[]
        vals=[]
        zs=logit.detach().cpu().numpy()
        for z,t,o in zip(zs,mark.detach().cpu().numpy(),obs.detach().cpu().numpy()):
            goal,a=bands(t.ravel(),o.ravel())
            x,tape=solve(z.ravel().astype('f8'),t[0,b:-b].ravel(),goal,a)
            vals.append(x.reshape(z.shape))
            ctx.tapes.append(tape)
        return torch.from_numpy(np.stack(vals)).to(logit)

    @staticmethod
    def backward(ctx,grad):
        a=grad.detach().cpu().numpy()
        dz=np.stack([reverse(g.ravel().astype('f8'),*tape).reshape(g.shape) for g,tape in zip(a,ctx.tapes)])
        return torch.from_numpy(dz).to(grad),None,None,None

def project(x,z,closed):
    d,r=x.other[:,:2].float().chunk(2,1)
    raw=4.*(d/r.clamp_min(1.))
    mark=raw.masked_fill((d<=0.)|closed,-1.)
    return Intercept.apply(z,mark,x.observed(),x.low.size(2))

def check():
    from .dual import Dual
    torch.manual_seed(18)
    for case in range(6):
        t=torch.rand(2,1,6,3,4,dtype=torch.double)*4.5
        t[t<.4]=-1.
        t[:case%3,:,2:-2]=-1.
        obs=torch.randint(1,5,t.shape)
        obs[:,:,2:4]=0
        if case==3:obs.fill_(0)
        w=(1.-(t-torch.arange(5)[None,:,None,None,None]).abs()).clamp_min(0.)
        z=torch.randn(2,1,2,3,4,dtype=torch.double,requires_grad=True)
        n=(w*(obs>0)).flatten(2).sum(-1)
        o=(w*(obs>=3)).flatten(2).sum(-1)
        ref=Dual.apply(z,w[:,:,2:-2],(o+1.)/(n+2.),.8*n/(n+64.),.015)
        new=Intercept.apply(z,t,obs,2)
        torch.testing.assert_close(new,ref,atol=1.e-8,rtol=1.e-8)
        g=torch.randn_like(new)
        a=torch.autograd.grad(ref,z,g)[0]
        b=torch.autograd.grad(new,z,g)[0]
        torch.testing.assert_close(a,b,atol=1.e-8,rtol=1.e-8)
        if case<2:assert torch.autograd.gradcheck(Intercept.apply,(z,t,obs,2))
    print('Sparse radial fit agrees with dense full-support forward/adjoint, including empty bands and crops.')
