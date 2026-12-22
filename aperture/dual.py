"""Observation-conditioned Bernoulli moment field with a small implicit adjoint.

For each episode, W has one column per missing voxel, v and a describe
observed oil proportion and reliability for each soft cell. The unique
dual minimizes sum_i softplus(z_i + w_i^T theta) - b^T theta
+ 0.5 theta^T D theta, with b = (1-a) W sigmoid(z) + a (W 1) v.
"""
import torch

def eq(z,w,v,a,ridge):
    n=w.sum(2,keepdim=True)
    prior=z.sigmoid()
    t0=w.bmm(prior)
    b=t0+a*(n*v-t0)
    D=.25+ridge*n
    theta=torch.zeros_like(v)
    for k in range(13):
        y=z+w.mT.bmm(theta)
        q=y.sigmoid()
        h=q*(1.-q)
        f=w.bmm(q)-b+D*theta
        H=(w*h.mT).bmm(w.mT)+torch.diag_embed(D[:,:,0])
        if k==12:
            break
        step=torch.linalg.solve_ex(H,f)[0]
        theta=theta-step/(step.abs().amax(1,keepdim=True)/2.).clamp_min(1.)
    return y,(theta,prior,q,H,n,t0),f

class Dual(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,w,v,a,ridge):
        B=len(z)
        logits=z.reshape(B,-1,1).double()
        weights=w.reshape(B,w.size(1),-1).double()
        rates=v.reshape(B,-1,1).double()
        trust=a.reshape(B,-1,1).double()
        y,cache,residual=eq(logits,weights,rates,trust,ridge)
        if not bool((residual.abs()/(1.+cache[4])<1.e-7).all()):
            raise ArithmeticError('Moment residual failed tolerance')
        ctx.save_for_backward(*cache,weights,rates,trust)
        ctx.shapes=(z.shape,w.shape,v.shape,a.shape)
        ctx.ridge=ridge
        return y.to(dtype=z.dtype).reshape_as(z)

    @staticmethod
    def backward(ctx,g):
        theta,p,q,H,n,t0,w,v,a=ctx.saved_tensors
        orig=g.dtype
        g=g.reshape(len(g),-1,1).double()
        b=torch.linalg.solve_ex(H,w.bmm(g))[0]
        x=g-q*(1.-q)*w.mT.bmm(b)
        dz=x+p*(1.-p)*w.mT.bmm((1.-a)*b)
        dw=None
        if ctx.needs_input_grad[1]:
            dw=theta*x.mT-b*(q.mT-(1.-a)*p.mT-a*v+ctx.ridge*theta)
        dv=b*a*n
        da=b*(n*v-t0)
        restore=lambda u,s:None if u is None else u.to(dtype=orig).reshape(s)
        return *(restore(x,s) for x,s in zip((dz,dw,dv,da),ctx.shapes)),None

def cells(x,closed,feature='shell',tilt=None):
    d,R=x.other[:,:2].float().chunk(2,1)
    valid=((d>0.)&(~closed)).float()
    if feature=='one':
        return valid
    if feature=='purity':
        h=(x.dry.float()-.5).clamp_min(0.)*2.
    elif feature=='wall':
        h=((d-1.)/5.).clamp(0.,1.)
    else:
        h=d/R.clamp_min(1.)
    if tilt is not None:
        h=h+.75*h*(1.-h)*tilt.tanh()
    n=5
    ix=torch.arange(n,dtype=h.dtype,device=h.device).view(1,-1,1,1,1)
    return (1.-((n-1.)*h-ix).abs()).clamp_min(0.)*valid

def targets(x,w,shrink=.8,adaptive=False):
    d=x.low.size(2)
    def stats(g,y):
        n=g.flatten(2).sum(-1)
        oils=(g*(y>=3)).flatten(2).sum(-1)
        return n,oils
    l,lo=stats(w[:,:,:d],x.low)
    h,hi=stats(w[:,:,-d:],x.high)
    n=h+l
    p=(lo+hi+1.)/(n+2.)
    a=shrink*n/(n+64.)
    if adaptive:
        dev=((lo+1.)/(l+2.)-(hi+1.)/(h+2.)).abs()
        a=a/(1.+3.*dev)
    return p,a

def adjust(x,z,closed,shrink=.8,ridge=.015,feature='shell',tilt=None,adaptive=False):
    w=cells(x,closed,feature,tilt)
    p,a=targets(x,w,shrink,adaptive)
    return Dual.apply(z,x.cut(w),p,a,ridge)

def check():
    torch.manual_seed(12)
    for k in (1,3,6):
        z=torch.randn(2,1,1,4,5,dtype=torch.float64,requires_grad=True)
        w=torch.rand(2,k,1,4,5,dtype=torch.float64)
        w[:,0,:,:2]=0
        w=(w/w.sum(1,keepdim=True).clamp_min(1.)).requires_grad_()
        v=torch.rand(2,k,dtype=z.dtype,requires_grad=True)
        a=torch.rand_like(v,requires_grad=True)
        assert torch.autograd.gradcheck(Dual.apply,(z,w,v,a,.015))
        u=Dual.apply(z,w,v,a*0.,.015)
        assert torch.allclose(z,u,atol=1.e-10)
        for sat in (-14.,12.):
            y=Dual.apply(z*0.+sat,w,v,a,.015)
            assert torch.isfinite(y).all()
    print('Moment field: small and saturated strata, zero weight limit, all adjoints OK.')
