"""Attenuated throat-to-body transmission in a component forest.

Let h be a positive real level in the dry hierarchy. A child j with parent p
retains (h_p/h_j)**gamma of its parent's conditional deviation. Choosing
conditional innovation variance s*(h_j - retention**2 * h_p) keeps all
one-site variances s*h_j regardless of the attenuation power. Thus this is
a covariance-shape control, not a prior-variance control. The LCA expression
for two nodes a,b is s*h_lca*(h_lca**2/(h_a*h_b))**gamma."""
from __future__ import annotations
import numpy as np
from numba import njit
from .forestgrad import _assemble, _project, _propagate, _correlate, _reassemble
from .portmixed import schur, backfit
from .forestread import Lattice, _scatter, _gather


def law(h,parent,gamma,strength):
    assert gamma>=0 and strength>0
    earlier=np.r_[h,0.][parent]
    tau=np.power(earlier/h,gamma)
    tau[parent<0]=0.
    return strength*(h-earlier*tau*tau),tau


@njit(cache=True)
def retain_solve(up,var,rho,retain,T):
    """2x2 block elimination with a possibly different retention at each edge."""
    n=len(up)
    precision=np.zeros((n,3))
    transfer=np.empty((n,4))
    t=T.shape[1]//2-1
    out=np.zeros((n,t*2))
    for j in range(n):
        p=up[j]
        u=1./(var[j]*(1.-rho*rho))
        l=u+T[j,0]+precision[j,0]
        r=u+T[j,1]+precision[j,1]
        z=-u*rho+precision[j,2]
        det=l*r-z*z
        m,v,b=r/det,l/det,-z/det
        # D_j = (W_j + Q_j^-1)^-1,  G_j = retain_j * D_j * Q_j^-1
        h=retain[j]
        a=h*u*(m-rho*b)
        d=h*u*(v-rho*b)
        f=h*u*(b-rho*m)
        g=h*u*(b-rho*v)
        transfer[j,0],transfer[j,1],transfer[j,2],transfer[j,3]=a,d,f,g
        if p>=0:
            precision[p,0]+=h*u*(h-a+rho*g)
            precision[p,1]+=h*u*(h-d+rho*f)
            precision[p,2]+=h*u*(-rho*h-f+rho*d)
        for k in range(0,t*2,2):
            i=out[j,k]+T[j,k+2]
            w=out[j,k+1]+T[j,k+3]
            out[j,k]=m*i+b*w
            out[j,k+1]=b*i+v*w
            if p>=0:
                out[p,k]+=a*i+g*w
                out[p,k+1]+=f*i+d*w
    for j in range(n-1,-1,-1):
        p=up[j]
        if p<0:
            continue
        a,d,f,g=transfer[j,0],transfer[j,1],transfer[j,2],transfer[j,3]
        for k in range(0,t*2,2):
            out[j,k]+=a*out[p,k]+f*out[p,k+1]
            out[j,k+1]+=g*out[p,k]+d*out[p,k+1]
    return out


@njit(cache=True)
def pull(up,var,rho,ret,state,v,dy,dt):
    for j in range(len(up)):
        p=up[j]
        a=state[j,0]
        b=state[j,1]
        x=v[j,0]
        y=v[j,1]
        if p>=0:
            a-=ret[j]*state[p,0]
            b-=ret[j]*state[p,1]
            x-=ret[j]*v[p,0]
            y-=ret[j]*v[p,1]
        v0=var[j]*(1.-rho*rho)
        dy[j]+=((x-rho*y)*a+(y-rho*x)*b)/(v0*var[j])
        if p>=0:
            dt[j]+=((x-rho*y)*state[p,0]+(y-rho*x)*state[p,1]+
                    (a-rho*b)*v[p,0]+(b-rho*a)*v[p,1])/v0


def newton(sys,a,w,q,ret,learn):
    s=np.zeros(len(a))
    tape=[]
    for _ in range(sys.iters):
        A,T=_assemble(len(q),sys.node,sys.side,sys.X,sys.y,w,a,s,sys.floor)
        Y=retain_solve(sys.up,q,sys.rho,ret,T)
        C=schur(A,q=T,Y=Y,ridge=sys.ridge)
        beta=np.linalg.solve(C[:,1:],C[:,0])
        F=backfit(Y,beta)
        z=_project(sys.node,sys.side,sys.X,beta,F)
        if learn:
            tape.append((s,z,T,Y,C,F))
        s=z
    return beta,F,tape


def vjp(sys,a,w,q,ret,tape,db,df):
    da=np.zeros_like(a)
    dw=np.zeros_like(w)
    dq=np.zeros_like(q)
    dt=np.zeros_like(ret)
    for s,z,T,Y,C,F in reversed(tape):
        b=np.concatenate([T[:,:2],df],axis=1)
        Z=retain_solve(sys.up,q,sys.rho,ret,b)
        vb=np.linalg.solve(C[:,1:],_correlate(T,Z,db,df))
        vf=_reassemble(Z,Y,vb)
        v=_project(sys.node,sys.side,sys.X,vb,vf)
        db=np.zeros_like(db)
        df=np.zeros_like(df)
        _propagate(sys.node,sys.side,sys.X,sys.y,w,a,sys.floor,s,z,v,db,df,dw,da)
        pull(sys.up,q,sys.rho,ret,F,vf,dq,dt)
    return da,dw,dq,dt


def evaluate(plan,gamma=1.,strength=.25,decay=3.,power=None,record=False):
    q,t=law(plan.stop/plan.resolution,plan.fit.up,gamma,strength)
    i=plan.points//plan.query[3]
    d=plan.band-1-np.minimum(i,plan.shape[0]-1-i)
    w=np.exp(-d/decay)
    if power is not None:
        w*=power.ravel()[plan.points]
    beta,F,_=newton(plan.fit,np.zeros_like(w),w,q,t,False)
    s=_scatter(*plan.query,beta,F,plan.dry.size).reshape((3,*plan.shape))
    return s,beta


def reference(sys,a,w,q,t):
    import torch
    n=len(q)
    k=sys.X.shape[1]
    J=a.new_zeros(len(a),k+2*n)
    J[:,:k]=torch.from_numpy(sys.X)
    J[torch.arange(len(a)),k+2*sys.node+sys.side]=1.
    S=torch.eye(n,dtype=a.dtype)
    ok=sys.up>=0
    S[torch.from_numpy(np.where(ok)[0]),torch.from_numpy(sys.up[ok]).long()]=-t[ok]
    K=S.T@((1./q)[:,None]*S)
    B=a.new_tensor([[1.,-sys.rho],[-sys.rho,1.]])/(1.-sys.rho**2)
    Q=torch.block_diag(torch.diag(torch.from_numpy(sys.ridge)),torch.kron(K.contiguous(),B))
    s=torch.zeros_like(a)
    for _ in range(sys.iters):
        p=(s+a).sigmoid()
        h=w*(p*(1.-p)).clamp(min=sys.floor)
        score=h*s+w*(torch.from_numpy(sys.y)-p)
        r=torch.linalg.solve(J.T@(h[:,None]*J)+Q,J.T@score)
        s=J@r
    return r[:k],r[k:].reshape(-1,2)


def exercise():
    import torch
    from .branch import tree,dense
    from .forestgrad import Joint
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(10281)
    maxima=np.zeros(6)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for i in range(48):
            T=tree(rng.integers(0,2+i%6,(3,4,4)))
            n=len(T)
            k=rng.integers(2,6)
            m=rng.integers(25,90)
            node=rng.integers(0,n,m,dtype='i4')
            side=rng.integers(0,2,m,dtype='i4')
            X=rng.normal(size=(m,k))
            y=rng.integers(0,2,m).astype('f8')
            sys=Joint(T.parent,node,side,X,y,rng.uniform(.05,.99),rng.uniform(.5,4,k),
                      iters=1+i%5,floor=[1.e-7,.01,.10][i%3])
            h=T.level.astype('f8')
            K=dense(T,T.span)
            gamma=i/12
            q,t=law(h,T.parent,gamma,.25)
            analytic=.25*K*np.power(K*K/np.outer(h,h),gamma)
            S=np.eye(n)
            u=T.parent>=0
            S[u,T.parent[u]]=-t[u]
            assert np.allclose(np.linalg.inv(S.T@(S/q[:,None])),analytic)
            assert np.allclose(analytic.diagonal(),.25*h)
            a,w=rng.normal(size=m),rng.uniform(.1,2.,m)
            b,f,tape=newton(sys,a,w,q,t,True)
            g,v=rng.normal(size=k),rng.normal(size=f.shape)
            ours=(b,f)+vjp(sys,a,w,q,t,tape,g,v)
            args=[torch.tensor(u,requires_grad=True) for u in (a,w,q,t)]
            br,fr=reference(sys,*args)
            adj=torch.autograd.grad(br@torch.tensor(g)+(fr*torch.tensor(v)).sum(),args)
            for j,(src,expected) in enumerate(zip(ours,(br,fr)+adj)):
                r=expected.detach().numpy()
                maxima[j]=max(maxima[j],np.max(np.abs(src-r)))
                assert np.allclose(src,r,atol=2.e-8,rtol=1.e-8),(j,i,maxima)
    print('48 LCA identities and dense derivatives checked:',maxima)
