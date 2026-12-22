"""A specimen-conditioned observation map, fitted by leave-centre-out likelihood.
In each forward pass, radius-three neighbourhoods contained in a visible band
set the local oil response to the wall and the phase field surrounding a site.
The unknown slab is never used to set the coefficients, even as a covariate.
"""
import torch
from torch.nn import functional as F
from .cohort import BAND
def box(x,n):
    for dim in (0,1,2):
        k=[1,1,1]
        k[dim]=n
        x=F.avg_pool3d(x,k,1,tuple(u//2 for u in k))
    return x
def cavity(x,n):
    return ((box(x,n)*(n**3)-x)/(n**3-1.)).clamp(0.,1.)

def profile(x,q):
    d,R,t,_,I=x.other[:,:5].float().chunk(5,1)
    u=x.dry.float()
    static=[u,d/5.,R/8.,t/8.,I/8.,d/R.clamp_min(1.),box(u,3),box(u,5),box(u,7),
            box(d/4.,5),F.max_pool3d(d,3,1,1)/5.,(d>0.).float()]
    return static,[cavity(q,n) for n in (3,5,7)]
def safe(v):
    return torch.sqrt(v+.0001)
def design(t,r,a,b):
    return torch.cat([torch.ones_like(r),t,t*t,r,a,b,r*r,a*a,b*b,safe(r),safe(a),
                      t*r,t*a],1)

def local_fit(X,y,v,steps=7,ridge=1.):
    B,C=X.shape[:2]
    # Do not use reduced-precision GEMM for the small normal equations.
    f=X.reshape(B,C,-1).double()
    z=y.reshape(B,1,-1).double()
    m=v.reshape(B,1,-1).double()
    gram=torch.eye(C,device=X.device,dtype=f.dtype)[None]*ridge
    beta=f.new_zeros(B,C,1)
    for i in range(steps):
        eta=beta.mT.bmm(f)
        p=eta.sigmoid()
        w=(p*(1.-p)).clamp_min(.005)
        H=(f*(w*m)).bmm(f.mT)+gram
        r=f.bmm(((z-p+w*eta)*m).mT)
        beta=torch.linalg.solve_ex(H,r)[0]
    return beta.to(dtype=X.dtype)

def apply(x,z,closed,alpha=.75,embed=None,steps=7,iteration=1,chunk=4):
    # Alpha can be a scalar or a field produced from dry geometry.
    ids=x.observed()
    v=torch.where(closed,0.,(F.max_pool3d(x.dry.float(),3,1,1)>=.5).float())
    true=(ids>=3).float()
    y=z
    for k in range(iteration):
        q=true+F.pad(y.sigmoid(),(0,0,0,0,BAND,BAND))
        static,ctx=profile(x,q)
        if embed is not None:
            static.append(embed)
        if k==0:
            # Explicit 3-voxel halo isolates the complete neighbourhood.
            def train(f):
                return torch.cat([f[:,:,3:BAND-3],f[:,:,-BAND+3:-3]],2)
            X=design(torch.cat([train(n) for n in static],1),*[train(n) for n in ctx])
            beta=local_fit(X,train(true),train(v),steps)
            del X
        results=[]
        hop=chunk if x.dry.size(-1)>128 else x.gap
        for a in range(BAND,BAND+x.gap,hop):
            def crop(f):
                return f[:,:,a:min(a+hop,BAND+x.gap)]
            feat=design(torch.cat([crop(j) for j in static],1),*[crop(n) for n in ctx])
            ans=beta.mT.bmm(feat.flatten(2))
            results.append(ans.view(len(z),1,*feat.shape[2:]))
            del feat
        shift=torch.cat(results,2)
        y=z*(1.-alpha)+alpha*shift
        y=y.masked_fill(x.cut(v)==0,-7.)
    return y

def test():
    from .d8data import Sample
    torch.manual_seed(47)
    d=torch.rand(2,1,32,12,12)
    u=torch.randint(1,4,(2,1,8,12,12))
    f=torch.rand(2,5,32,12,12)
    x=Sample(u,u.flip(2),16,d,f)
    z=torch.randn(2,1,16,12,12,requires_grad=True)
    a=torch.zeros_like(d,dtype=torch.bool)
    e=apply(x,z,a,1.)
    g=torch.autograd.grad(e[0,0,8,5,6],z)[0]
    assert g[1].abs().max()==0 and g.abs().max()>0
    assert g[0,0,8,5,6].abs()<1.e-6 and g[:,:,0].abs().max()==0
    y=z.detach().clone()
    y[0,0,8,5,6]+=8.
    assert abs(apply(x,y,a,1.)[0,0,8,5,6]-e[0,0,8,5,6])<1.e-5
    assert torch.isfinite(apply(x,z,a,1.,steps=7,iteration=2)).all()
    print('Verified isolation across samples, centre exclusion and locality.')
