"""Limits on what two measured bands can tell us about a latent query.

Gaussian calculations only. They bound the fraction of variance that can
be explained for the prior on the branch residual, not for true oil labels.
The decoder and shared trend are outside this calculation."""
from __future__ import annotations
import numpy as np


def limits(near,far,x,L,gamma,ell=100.):
    """The two ratios correspond to the z=0 and z=L observations respectively.

    x is measured from z=0, not necessarily from the better connected side.
    Returns two upper bounds (any paired separator; side-specific separator)
    and the corresponding bound if axial decorrelation is ignored.
    """
    a,b,z=np.broadcast_arrays(np.asarray(near),np.asarray(far),np.asarray(x))
    if not (L>0 and ell>0 and gamma>=0 and np.all((a>=0)&(b>=0)&(a<=1)&(b<=1)&(z>=0)&(z<=L))):
        raise ValueError('Outside the domain of the two-face law')
    small=np.minimum(a,b)**(1.+2.*gamma)
    large=np.maximum(a,b)**(1.+2.*gamma)
    d=np.where(a>=b,z,L-z)
    one=np.exp(-2.*d/ell)
    # Conditional variance of the OU bridge. expm1 avoids loss when ell is large.
    res=(-np.expm1(-2.*z/ell))*(-np.expm1(-2.*(L-z)/ell))/(-np.expm1(-2.*L/ell))
    both=1.-res
    return large*both,small*both+(large-small)*one,large


def field(fields,ids,b,zone,gamma,ell=100.):
    from .exposure import observe,levels
    h=levels(fields)[b:-b][zone]
    directions=observe(fields,ids,b,True)
    sides=np.array([np.clip(v[b:-b][zone],0.,1.) for v in directions])
    r0,r1=np.maximum(sides[0],sides[1]),np.maximum(sides[2],sides[3])
    x=np.arange(1,len(h)+1,dtype='f4')[:,None,None]
    c,a,m=limits(r0,r1,x,len(h)+1,gamma,ell)
    assert np.all((a<=c+2.e-6)&(c<=m+2.e-6)) and np.all((h>0)|(m==0))
    return dict(height=h,lower=r0,upper=r1,by_side=a,paired=c,spatial=m)


def meet(parent,h):
    # Independent construction using ancestor sets rather than a voxel DSU.
    out=np.zeros((len(h),len(h)))
    paths=[]
    for j in range(len(h)):
        p=parent[j]
        path={j}
        if p!=-1:
            assert p<j and h[p]<h[j]
            path|=paths[p]
        paths.append(path)
    for j,u in enumerate(paths):
        for k,v in enumerate(paths):
            out[j,k]=max((h[i] for i in u&v),default=0.)
    return out


def dense(parent,h,gamma,L,ell,s,sites,faces,queries):
    """Covariance from the structural equation (independent innovations).

    Do not build the matrix using the common-ancestor formula under test.
    """
    n=len(h)
    P=np.eye(n)
    q=np.empty(n)
    for j in range(n):
        p=parent[j]
        q[j]=s*h[j]
        if p>=0:
            t=(h[p]/h[j])**gamma
            q[j]-=s*h[p]*t*t
            P[j]+=t*P[p]
    G=(P*q)@P.T
    B=meet(parent,h)
    d=np.sqrt(h[:,None]*h[None])
    assert np.allclose(G,s*d*(B/d)**(1.+2.*gamma),atol=1.e-10,rtol=1.e-10)
    tau=np.array(faces,dtype='f8')*L
    y=np.array(sites,dtype='i4')
    query=np.array(queries,dtype='f8')
    X=np.arange(n)
    A=np.tile(X,len(query))
    comp=np.repeat(query,n)
    K=G[y[:,None],y[None]]*np.exp(-np.abs(tau[:,None]-tau[None])/ell)
    C=G[A[:,None],y[None]]*np.exp(-np.abs(comp[:,None]-tau[None])/ell)
    reduced=np.sum(C*np.linalg.solve(K,C.T).T,axis=1)/(s*h[A])
    def ratio(face):
        return (B[:,y[tau==face*L]].max(1,initial=0.)/h)[A]
    r0=ratio(0)
    r1=ratio(1)
    both,side,plain=limits(r0,r1,comp,L,gamma,ell)
    def good(a,b,eps=5.e-10):
        assert np.all(a<=b+eps),(np.max(a-b),L,ell,gamma)
    good(0.,reduced)
    good(reduced,side)
    good(side,both)
    good(both,plain)
    good(plain,1.)
    flip=limits(r1,r0,L-comp,L,gamma,ell)
    assert np.allclose(side,flip[1],atol=1.e-10)
    good(limits(r0,r1,comp,L,gamma+.5,ell)[1],side)
    return reduced,side,both


def verify():
    rng=np.random.default_rng(239010)
    total=tighter=tightcases=0
    bound=0.
    for i in range(256):
        n=int(rng.integers(2,25))
        parent=np.full(n,-1,dtype='i4')
        h=np.zeros(n)
        for j in range(n):
            if j and rng.random()<.87:
                parent[j]=rng.integers(j)
                h[j]=h[parent[j]]
            h[j]+=rng.integers(1,24)/3.
        L=rng.integers(1,73)
        ell=np.exp(rng.uniform(-.5,7.1))
        s=np.exp(rng.uniform(-2.,2.))
        gamma=0. if i%5==0 else rng.uniform(.01,5.)
        p=[.0,.07,.3,.7,1.][i%5]
        y,f=np.where(rng.random((n,2))<p)
        a,b,c=dense(parent,h,gamma,L,ell,s,y,f,np.linspace(0,L,7))
        total+=len(a)
        tighter+=np.count_nonzero(c>b+1.e-6)
        bound=max(bound,float(np.max(a-b)))
    # Stronger side observed at the higher separator. The lower separator
    # observed from both sides suffices for equality at the third node.
    for g in (0.,.5,2.,4.):
        for L,ell in ((33.,100.),(17.,4.),(6.,1.e4)):
            for e in (0,1):
                for sites,faces in [([0,0,1],[0,1,e]),([1],[e]),([0,0],[0,1]),([],[])]:
                    a,b,c=dense([-1,0,1],np.array([1.,2.,3.]),g,L,ell,.25,sites,faces,np.linspace(0.,L,11))
                    assert np.allclose(a[2::3],b[2::3],atol=1.e-9,rtol=1.e-9)
                    tightcases+=len(a[2::3])
    print('Dense Gaussian queries',total,'largest excess over bound',bound,
          'tighter than paired',tighter,'attainment checks',tightcases)
