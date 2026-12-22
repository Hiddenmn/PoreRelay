"""Fit a local oil response from the labelled planes of the current specimen.

All sufficient statistics are computed entirely within the measured bands.
Use labelled planar neighbours for shorter supports. Missing coordinates
contribute neither oil nor dry counts to the band statistics.
"""
import torch
import torch.nn.functional as F
from .radial import project as radial
from .cohort import BAND

def box(a,dim=3):
    step=(3,3,3) if dim==3 else (1,3,3)
    return F.avg_pool3d(a,step,1,tuple(s//2 for s in step))

def neighbours(a,dim=3):
    # Square/cubic annuli have eight / twenty-six and sixteen / ninety-eight
    # distinct neighbours. Centre values cancel before the fit and the query.
    s=box(a,dim)*(3**dim)
    step=(5,5,5) if dim==3 else (1,5,5)
    t=F.avg_pool3d(a,step,1,tuple(u//2 for u in step))*(5**dim)
    return ((s-a)/(3**dim-1.)).clamp(0.,1.),((t-s)/(5**dim-3**dim)).clamp(0.,1.)

def basis(dry,rho,d,bulk,a,b):
    return torch.cat([torch.ones_like(dry),dry,rho,d,bulk,a,b,
                      a*a,b*b,a*dry,a*rho,a*d,a*bulk],1)

def fit(X,y,w):
    # Small ridge logistic fit, no centre score in the design matrix.
    B,C=X.shape[:2]
    X=X.float().flatten(2)
    y=y.float().flatten(2)
    w=w.float().flatten(2)
    eye=torch.eye(C,device=X.device,dtype=torch.double)[None]
    beta=torch.zeros((B,C,1),device=X.device,dtype=torch.float32)
    for _ in range(6):
        raw=beta.mT.bmm(X)
        p=raw.sigmoid()
        v=w*(p*(1.-p)).clamp_min(.005)
        hess=(X*v).bmm(X.mT).double()+eye
        r=X.bmm(((y-p)*w+v*raw).mT).double()
        beta=torch.linalg.solve_ex(hess,r)[0].float()
    return beta

def local(x,z,closed):
    ids=x.observed()
    valid=ids>0
    all_bands=bool(((valid[:,:,:BAND].sum((-1,-2))>0).sum(-1)>=5).all()
                   and ((valid[:,:,-BAND:].sum((-1,-2))>0).sum(-1)>=5).all())
    dim=3 if all_bands else 2
    dry=x.dry.float()
    d,r=x.other[:,:2].float().chunk(2,1)
    g=(dry,d/r.clamp_min(1.),d/5.,box(dry,dim))
    # The measured bands are separated even when the gap is short.
    vals=(ids>=3).float()
    near1,near2=neighbours(vals,dim)
    quality=(~closed)&valid&(F.max_pool3d(dry,3,1,1)>=.5)
    if dim==3:
        # Multiple adjacent sections must be visible so the 5^3 footprint
        # used in the fit never contains a hidden or unmeasured plane.
        full=(valid.sum((-1,-2))>0).float()[...,None,None]
        valid_center=F.avg_pool3d(full,(5,1,1),1,(2,0,0))>.99
        quality=quality&valid_center
    def ends(v):
        return torch.cat([v[:,:,:BAND],v[:,:,-BAND:]],2)
    if len(z)==1 and z.size(-1)>128:
        # Avoid materializing the regression matrix at sites far from pores.
        take=quality[0,0]
        def grab(v):return v[0,0][take][None,None]
        beta=fit(basis(*[grab(v) for v in (*g,near1,near2)]),grab(vals),grab(quality))
    else:
        beta=fit(basis(*[ends(v) for v in (*g,near1,near2)]),ends(vals),ends(quality))
    del near1,near2
    filled=vals+F.pad(z.sigmoid(),(0,0,0,0,BAND,BAND))
    a,b=neighbours(filled,dim)
    eta=0.
    # Unroll exactly the same terms at the query sites to limit peak memory.
    def part(s):return x.cut(s)
    u,v=part(a),part(b)
    for j,h in enumerate((1.,*map(part,g),u,v,u*u,v*v,*(u*part(v_) for v_ in g))):
        eta=eta+h*beta[:,j:j+1,:,None,None]
    return eta

def calibrate(x,z,closed,mode):
    if mode in ('radial','combined'):
        z=radial(x,z,closed)
    if mode in ('local','combined','soft','medium'):
        eta=local(x,z,closed)
        band=1.5 if mode!='soft' else .75
        z=z+band*((eta-z)/3.).tanh()
    return z.masked_fill(x.cut(closed),-7.)

def check():
    from .d8data import Sample
    from .d8span import limited
    torch.manual_seed(14)
    shape=(2,1,32,15,15)
    labels=torch.randint(1,4,shape)
    template=Sample(labels[:,:,:8],labels[:,:,-8:],16,torch.rand(shape),torch.rand(2,5,32,15,15))
    shut=torch.zeros_like(labels,dtype=torch.bool)
    for n in (1,4,8):
        a=limited(template,n)
        z=torch.empty((2,1,16,15,15)).normal_().requires_grad_()
        centre=local(a,z,shut)[0,0,8,7,7]
        grad=torch.autograd.grad(centre,z)[0]
        assert grad[1].abs().max()==0. and abs(float(grad[0,0,8,7,7]))<1.e-6
        assert grad[0].abs().max()>0
        y=calibrate(a,z,shut,'combined')
        y[0].square().mean().backward()
        assert torch.isfinite(z.grad).all() and z.grad[1].abs().max()==0.
    print('Per-band fit: local centre exclusion, batch isolation and sparse support passed.')
