"""Best-case information in a set of band positions, without reading their values.

For a logit energy, curvature in each measured offset is bounded by w/4.
The inverse of this dominating precision lower bounds marginal variances.
We calculate just the endpoint diagonal blocks of the inverse, including
the rank-five correction due to the estimated (not fixed) common trend.
Ideal mode instead reveals the latent variables observed on each side."""
from __future__ import annotations
import numpy as np
from .retained import law
from .bridgeforest import coeff


def blocks(parent,variance,t,rho,d,f=None,xwx=None,fixed=None):
    """Diagonal 2x2 blocks of J^{-1}. Parents after children. Hard clamps optional.

    d[j,e] is total measurement precision. f is n by 2 by k. xwx
    includes the precision of the common trend. Boolean clamps, if used,
    delete rows and columns of J (conditioning on perfect observations).
    """
    n=len(parent)
    k=0 if f is None else f.shape[-1]
    assert d.shape==(n,2) and np.all(d>=0)
    assert np.all((parent==-1)|((np.arange(n)<parent)&(parent<n)))
    assert np.all(variance>0) and 0<=rho<1
    q0=np.array([[1.,-rho],[-rho,1.]])/(1.-rho*rho)
    precision=q0/variance[:,None,None]
    eye=np.arange(2)
    work=precision.copy()
    work[:,eye,eye]+=d
    rhs=f.copy() if k else np.empty((n,2,0))
    cond=np.zeros_like(work)
    gains=np.zeros_like(work)
    obs=np.zeros((n,2),bool) if fixed is None else fixed
    assert obs.dtype==bool and obs.shape==d.shape
    for j,p in enumerate(parent):
        a,b=obs[j]
        m=work[j]
        c=cond[j]
        if a:
            if not b:c[1,1]=1./m[1,1]
        elif b:
            c[0,0]=1./m[0,0]
        else:
            u,v,w=m[0,0],m[0,1],m[1,1]
            det=u*w-v*v
            assert det>0
            c[0,0]=w/det
            c[1,1]=u/det
            c[0,1]=c[1,0]=-v/det
        if k:
            rhs[j]=c@rhs[j]
        if p>=0:
            bq=t[j]*precision[j]
            gains[j]=c@bq
            work[p]+=t[j]*bq-bq@gains[j]
            if k:
                rhs[p]+=bq@rhs[j]
    for j in range(n-1,-1,-1):
        p=parent[j]
        if p<0:continue
        g=gains[j]
        cond[j]+=g@cond[p]@g.T
        if k:rhs[j]+=g@rhs[p]
    if k:
        assert xwx.shape==(k,k)
        s=xwx-f.reshape(-1,k).T@rhs.reshape(-1,k)
        assert np.allclose(s,s.T,atol=1.e-6)
        l=np.linalg.cholesky(.5*(s+s.T))
        m=np.linalg.solve(l,rhs.reshape(-1,k).T).T.reshape(n,2,k)
        cond+=m@m.transpose(0,2,1)
    return cond


def readings(n,idx,faces,design,prec,ridge=2.):
    """Sufficient statistics for the extremal logit Hessian."""
    k=design.shape[1]
    assert np.all((faces>=0)&(faces<=1)) and np.all((idx>=0)&(idx<n)) and ridge>0
    assert np.all(prec>=0) and len(prec)==len(idx)==len(design)==len(faces)
    tag=idx*2+faces
    def combine(x):
        return np.bincount(tag,weights=x,minlength=2*n).reshape(n,2).astype('f8')
    y=prec[:,None]*design
    h=design.T@y+np.eye(k)*ridge
    f=np.stack([combine(a) for a in y.T],axis=2)
    return combine(prec),f,h


def reduction(pair,conditional,height,strength,left,right,rho):
    """Normalized variance that the measurements can explain at each query."""
    h=height*strength
    assert pair.ndim==3 and len(pair)==len(left)==len(right)
    out=np.zeros(pair.shape,dtype='f4')
    for i,(a,b) in enumerate(zip(left,right,strict=True)):
        q=np.array([a,b])
        chi=a*a+b*b+2*rho*a*b
        bound=chi-q@(conditional@q).T/h
        assert np.all(bound>=-1.e-7) and np.all(bound<=chi+1.e-7)
        out[i]=np.r_[bound.clip(0.,chi),0.][pair[i]]
    return out


def known_geometry(geom,dry,valid,b,zone,power=2.,strength=.25,length=100.,counts=(1,4,8)):
    """Compare designs, changing only which band locations are revealed."""
    from .branch import tree
    from .exposure import levels
    from .portmixed import design
    from .supportlaw import field
    assert valid.dtype==bool and not valid[b:-b].any()
    assert valid.shape==dry.shape and 0<b<len(dry)/2
    assert all(0<count<=b for count in counts) and list(counts)==sorted(set(counts))
    t=tree(levels(geom))
    pair=t.node[b:-b][zone]
    h=t.level/3.
    var,tau=law(h,t.parent,power,strength)
    rho,a,c=coeff(dry.shape[0],b,length)
    positions=np.flatnonzero(valid&(t.node>=0))
    X=design(geom,dry,positions,0)
    z=positions//(dry.shape[1]*dry.shape[2])
    e=(z>=b).astype('i4')
    age=b-1-np.minimum(z,len(dry)-1-z)
    assert np.all((age>=0)&(age<b))
    index=t.node.ravel()[positions]
    access=field(geom,valid.astype('u1'),b,zone,power,length)
    above=access['by_side']
    inner=valid.copy()
    inner[:b-1]=False
    if b>1:inner[-b+1:]=False
    single=field(geom,inner.astype('u1'),b,zone,power,length)
    diff=(access['lower']>single['lower']+1.e-6)|(access['upper']>single['upper']+1.e-6)
    covers=np.array([b-1,len(dry)-b])
    missing=int(((dry[covers]>=.5)&(~valid[covers])).sum())
    if missing==0:
        assert not diff.any()
    def score(blocks1):
        return reduction(pair,blocks1,h,strength,a[b:-b],c[b:-b],rho)
    data={'pore':pair>=0,'by_side':above}
    info={'missing':missing,'different':int(diff.sum())}
    previous=0.
    ideal=0.
    for m in counts:
        used=age<m
        w=np.exp(-age[used]/3.)*.25
        d,f,hxx=readings(len(t),index[used],e[used],X[used],w)
        j=blocks(t.parent,var,tau,rho,d,f,hxx)
        fixed=blocks(t.parent,var,tau,rho,d)
        revealed=blocks(t.parent,var,tau,rho,np.zeros_like(d),fixed=d>0)
        bounded=score(j)
        known=score(fixed)
        perfect=score(revealed)
        assert np.all(bounded<=known+1.e-6) and np.all(known<=perfect+1.e-6)
        assert np.all(ideal<=perfect+1.e-6) and np.all(perfect<=above+3.e-6)
        assert np.all(previous<=bounded+1.e-6)
        data.update({f'budget{m}':bounded,f'state{m}':perfect,f'known{m}':known})
        active=(d>0)
        info[m]=dict(nodes=len(t),measured=len(w),endpoint_states=int(active.sum()),
                     observed_nodes=int(active.any(1).sum()))
        previous,ideal=bounded,perfect
    return data,info


def verify():
    """Compare selected blocks with full conditioning on irregular forests."""
    rng=np.random.default_rng(100274)
    worst=0.
    total=0
    for r in range(144):
        n=int(rng.integers(1,22))
        p=np.full(n,-1,dtype='i4')
        h=np.empty(n)
        for j in range(n-1,-1,-1):
            h[j]=rng.integers(1,20)/3.
            if j<n-1 and rng.random()>.12:
                p[j]=rng.integers(j+1,n)
                h[j]+=h[p[j]]
        rate=rng.uniform(0.,4.) if r%7 else 0.
        strength=rng.uniform(.03,1.8)
        rho=rng.uniform(.005,.9995)
        v,t=law(h,p,rate,strength)
        # Independent construction from the generative recursion.
        u=np.eye(n)
        for j in range(n-1,-1,-1):
            if p[j]>=0:u[j]+=t[j]*u[p[j]]
        C=np.array([[1.,rho],[rho,1.]])
        raw=np.kron((u*v)@u.T,C)
        pri=np.linalg.inv(raw)
        k=5
        m=0 if r%9==0 else rng.integers(2,8*n+3)
        idx=rng.integers(0,n,m)
        faces=rng.integers(0,2,m)
        X=rng.normal(size=(m,k))
        w=np.exp(rng.uniform(-5,4,m))
        d,f,hxx=readings(n,idx,faces,X,w)
        Z=np.eye(2*n)[idx*2+faces]
        V=np.concatenate([Z,X],axis=1)
        B=np.zeros((2*n+k,2*n+k))
        B[:2*n,:2*n]=pri
        B[2*n:,2*n:]=2.*np.eye(k)
        B+=V.T@(w[:,None]*V)
        for mode in range(4):
            clamps=np.zeros((n,2),bool)
            if mode==1:
                clamps=d>0
            elif mode==2:
                clamps=rng.random((n,2))<.4
            trend=mode in (0,2)
            fit=B if trend else B[:2*n,:2*n]
            z=~np.r_[clamps.ravel(),np.zeros(k if trend else 0,bool)]
            inverse=np.zeros_like(fit)
            inverse[np.ix_(z,z)]=np.linalg.inv(fit[np.ix_(z,z)])
            diag=np.stack([inverse[2*j:2*j+2,2*j:2*j+2] for j in range(n)])
            est=blocks(p,v,t,rho,d,f if trend else None,hxx if trend else None,fixed=clamps)
            assert np.allclose(est,diag,atol=1.e-8,rtol=1.e-8)
            worst=max(worst,float(np.max(np.abs(est-diag))))
            total+=n
    print('Checked endpoint inverse blocks',total,'largest absolute difference',worst)


def quadrature():
    """One state with a nuisance trend. Independently integrate the logistic density."""
    from scipy.special import roots_hermitenorm
    x,w=roots_hermitenorm(192)
    weights=w[:,None]*w[None,:]/(2*np.pi)
    worst=np.inf
    n=0
    for h in [.5,2.,6.]:
        for k in [.05,.5,1.]:
            for offset in (-1.,0.,1.5):
                for count,oil in [(1,0),(1,1),(4,2),(5,1),(10,6)]:
                    trend=x[:,None]/np.sqrt(2.)
                    state=x[None,:]*np.sqrt(.25*h)
                    z=offset+trend+state
                    weight=weights*np.exp(k*(oil*z-count*np.logaddexp(0.,z)))
                    weight/=weight.sum()
                    samples=np.stack(np.broadcast_arrays(trend,state),axis=-1).reshape(-1,2)
                    centred=samples-weight.ravel()@samples
                    cov=(centred.T*weight.ravel())@centred
                    hessian=np.diag([2.,1./(.25*h)])+k*count*np.ones((2,2))*.25
                    covariance_min=np.linalg.inv(hessian)
                    error=np.linalg.eigvalsh(cov-covariance_min)[0]
                    assert error>=-1.e-9
                    worst=min(worst,error)
                    n+=1
    print('Logistic densities by quadrature',n,'smallest covariance residual eigenvalue',worst)
