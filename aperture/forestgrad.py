"""Exact derivatives through finite joint forest/Newton updates.

Inputs: one fixed dry hierarchy and design, arbitrary offsets at observations,
positive observation weights, positive variances for each tree increment.
The solve operates on two coordinates per component, never on a dense
pore-to-pore matrix. Jacobians of the finite algorithm, not of a hypothetical
converged optimum, are used for gradient-based learning."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numba import njit
from .portmixed import factor, schur, backfit


@njit(cache=True)
def _assemble(n,node,side,X,y,power,offset,previous,floor):
    k=X.shape[1]
    h=np.zeros((n,4+2*k))
    A=np.zeros((k,k+1))
    for i in range(len(y)):
        j=node[i]
        s=side[i]
        t=previous[i]
        p=1./(1.+np.exp(-t-offset[i]))
        w=power[i]*max(p*(1.-p),floor)
        b=w*t+power[i]*(y[i]-p)
        h[j,s]+=w
        h[j,2+s]+=b
        for a in range(k):
            u=X[i,a]*w
            h[j,4+2*a+s]+=u
            A[a,0]+=b*X[i,a]
            for l in range(k):
                A[a,1+l]+=u*X[i,l]
    return A,h


@njit(cache=True)
def _project(node,side,X,b,f):
    out=np.empty(len(X))
    for i in range(len(X)):
        z=f[node[i],side[i]]
        for j in range(len(b)):
            z+=X[i,j]*b[j]
        out[i]=z
    return out


@njit(cache=True)
def _correlate(st,Z,b,v):
    p=b.copy()
    for j in range(len(Z)):
        for k in range(len(p)):
            p[k]-=st[j,k*2+4]*Z[j,0]+st[j,k*2+5]*Z[j,1]
    return p


@njit(cache=True)
def _reassemble(Z,Y,v):
    ans=Z.copy()
    for j in range(len(Y)):
        for k in range(len(v)):
            ans[j,0]-=Y[j,2+2*k]*v[k]
            ans[j,1]-=Y[j,3+2*k]*v[k]
    return ans


@njit(cache=True)
def _propagate(node,side,X,y,w,a,floor,previous,current,v,db,dF,gw,ga):
    for i in range(len(v)):
        p=1./(1.+np.exp(-previous[i]-a[i]))
        d=p*(1.-p)
        t=max(d,floor)
        h=d*(1.-2*p) if d>floor else 0.
        gap=previous[i]-current[i]
        gw[i]+=v[i]*(y[i]-p+t*gap)
        ga[i]+=w[i]*v[i]*(-d+h*gap)
        adj=w[i]*v[i]*(t-d+h*gap)
        dF[node[i],side[i]]+=adj
        for k in range(len(db)):
            db[k]+=X[i,k]*adj


@njit(cache=True)
def _increments(up,var,rho,f,z,df):
    for j in range(len(up)):
        p=up[j]
        a=f[j,0]
        b=f[j,1]
        x=z[j,0]
        y=z[j,1]
        if p>=0:
            a-=f[p,0]; b-=f[p,1]
            x-=z[p,0]; y-=z[p,1]
        df[j]+=(a*x+b*y-rho*(a*y+b*x))/((1.-rho*rho)*var[j]*var[j])


@dataclass
class Joint:
    up: np.ndarray
    node: np.ndarray
    side: np.ndarray
    X: np.ndarray
    y: np.ndarray
    rho: float
    ridge: np.ndarray
    iters: int=5
    floor: float=.01

    def forward(self,a,w,q,record=True):
        assert len(q)==len(self.up) and len(a)==len(w)==len(self.y)==len(self.X)
        s=np.zeros(len(a))
        tape=[]
        for _ in range(self.iters):
            A,T=_assemble(len(q),self.node,self.side,self.X,self.y,w,a,s,self.floor)
            Y,V=factor(self.up,q,self.rho,T)
            C=schur(A,T,Y,self.ridge)
            beta=np.linalg.solve(C[:,1:],C[:,0])
            F=backfit(Y,beta)
            z=_project(self.node,self.side,self.X,beta,F)
            if record:
                tape.append((s,z,T,Y,C,F))
            s=z
        return beta,F,tape

    def backward(self,a,w,q,tape,db,df):
        da=np.zeros_like(a)
        dw=np.zeros_like(w)
        dq=np.zeros_like(q)
        for s,z,T,Y,C,F in reversed(tape):
            y=np.concatenate([T[:,:2],df],axis=1)
            Z,_=factor(self.up,q,self.rho,y)
            # A [v_beta,v_F] = [db,df]. Same Cholesky-free block factors, one new RHS.
            vb=np.linalg.solve(C[:,1:],_correlate(T,Z,db,df))
            vf=_reassemble(Z,Y,vb)
            v=_project(self.node,self.side,self.X,vb,vf)
            db=np.zeros_like(db)
            df=np.zeros_like(df)
            _propagate(self.node,self.side,self.X,self.y,w,a,self.floor,s,z,v,db,df,dw,da)
            _increments(self.up,q,self.rho,F,vf,dq)
        return da,dw,dq
