"""Finite-IRLS regression on a marked aperture forest.

An increment is a vector, not a shared scalar. Each wet-band or query voxel
projects the local vector onto the unit direction produced by its dry geometry.
The face pair is whitened. Covariance therefore factors into three terms:
bottleneck, inner product of marks and end correlation. Solves use only tree
blocks and the dense trend Schur complement; no voxel-pair array is used.
"""
import numpy as np
import torch
from numba import njit
from .forestread import Lattice
from .retained import law

@njit(cache=True)
def assemble(N,idx,design,H,s,a,w,y,floor):
    D=H.shape[1]
    k=design.shape[1]
    mat=np.zeros((N,D,D))
    rhs=np.zeros((N,D,k+1))
    C=np.zeros((k,k+1))
    for i in range(len(y)):
        j=idx[i]
        t=s[i]
        p=1./(1.+np.exp(-t-a[i]))
        u=w[i]*max(p*(1.-p),floor)
        b=u*t+w[i]*(y[i]-p)
        for d in range(D):
            rhs[j,d,0]+=b*H[i,d]
            v=u*H[i,d]
            for f in range(D):
                mat[j,d,f]+=v*H[i,f]
            for f in range(k):
                rhs[j,d,1+f]+=v*design[i,f]
        for d in range(k):
            C[d,0]+=b*design[i,d]
            v=u*design[i,d]
            for f in range(k):
                C[d,1+f]+=v*design[i,f]
    return mat,rhs,C

@njit(cache=True)
def tri(L,R):
    for i in range(len(L)):
        for k in range(i):
            for a in range(R.shape[1]):
                R[i,a]-=L[i,k]*R[k,a]
        for a in range(R.shape[1]):
            R[i,a]/=L[i,i]
    for i in range(len(L)-1,-1,-1):
        for k in range(i+1,len(L)):
            for a in range(R.shape[1]):
                R[i,a]-=L[k,i]*R[k,a]
        for a in range(R.shape[1]):
            R[i,a]/=L[i,i]

@njit(cache=True)
def eliminate(up,q,t,B,r):
    # In-place Cholesky factors and retained solutions of all local blocks.
    D=B.shape[1]
    transfer=np.empty((len(q),D,D))
    R=r.copy()
    for j in range(len(q)):
        p=up[j]
        precision=1./q[j]
        for a in range(D):
            B[j,a,a]+=precision
            for b in range(D):
                transfer[j,a,b]=t[j]*precision if a==b else 0.
            for b in range(a+1):
                v=B[j,a,b]
                for k in range(b):
                    v-=B[j,a,k]*B[j,b,k]
                if a==b:
                    assert v>0.
                    B[j,a,b]=np.sqrt(v)
                else:
                    B[j,a,b]=v/B[j,b,b]
        tri(B[j],R[j])
        if p<0:
            continue
        tri(B[j],transfer[j])
        for a in range(D):
            B[p,a,a]+=t[j]*t[j]*precision
            for b in range(D):
                B[p,a,b]-=t[j]*precision*transfer[j,a,b]
            for b in range(R.shape[2]):
                R[p,a,b]+=t[j]*precision*R[j,a,b]
    extend(up,transfer,R)
    return transfer,R

@njit(cache=True)
def extend(up,W,R):
    D=W.shape[1]
    for j in range(len(up)-1,-1,-1):
        p=up[j]
        if p>=0:
            for a in range(D):
                for b in range(D):
                    for k in range(R.shape[2]):
                        R[j,a,k]+=W[j,a,b]*R[p,b,k]

@njit(cache=True)
def adjoint(up,q,t,B,W,g):
    V=g.reshape(len(up),g.shape[1],1).copy()
    for j in range(len(up)):
        p=up[j]
        tri(B[j],V[j])
        if p>=0:
            for a in range(g.shape[1]):
                V[p,a,0]+=V[j,a,0]*t[j]/q[j]
    extend(up,W,V)
    return V.reshape(len(up),g.shape[1])

@njit(cache=True)
def project(idx,X,H,b,F):
    s=np.zeros(len(idx))
    for i in range(len(idx)):
        for k in range(len(b)):
            s[i]+=X[i,k]*b[k]
        for k in range(H.shape[1]):
            s[i]+=H[i,k]*F[idx[i],k]
    return s

@njit(cache=True)
def propagate(idx,X,H,s,z,prev,U,v,V,a,w,labels,floor,gw,ga,dH):
    db=np.zeros(X.shape[1])
    df=np.zeros_like(U)
    for i in range(len(s)):
        j=idx[i]
        p=1./(1.+np.exp(-s[i]-a[i]))
        d=p*(1.-p)
        h=max(d,floor)
        hp=d*(1.-2*p) if d>floor else 0.
        gap=s[i]-z[i]
        residual=labels[i]-p+h*gap
        gw[i]+=v[i]*residual
        ga[i]+=v[i]*w[i]*(-d+hp*gap)
        r=v[i]*w[i]*(h-d+hp*gap)
        for k in range(X.shape[1]):
            db[k]+=r*X[i,k]
        for k in range(H.shape[1]):
            df[j,k]+=r*H[i,k]
            dH[i,k]+=w[i]*(residual*V[j,k]-h*v[i]*U[j,k])+r*prev[j,k]
    return db,df

@njit(cache=True)
def penalty(up,q,t,U,V,dq,dt):
    for j in range(len(up)):
        p=up[j]
        for k in range(U.shape[1]):
            a=U[j,k]
            b=V[j,k]
            if p>=0:
                a-=t[j]*U[p,k]
                b-=t[j]*V[p,k]
                dt[j]+=(a*V[p,k]+b*U[p,k])/q[j]
            dq[j]+=a*b/(q[j]**2)

def fit(sys,H,a,w,q,t,learn):
    D=H.shape[1]
    k=sys.X.shape[1]
    n=len(q)
    s=np.zeros(len(a))
    trace=[]
    for _ in range(sys.iters):
        P,A,C=assemble(n,sys.node,sys.X,H,s,a,w,sys.y,sys.floor)
        W,Y=eliminate(sys.up,q,t,P,A)
        R=A.reshape(n*D,k+1)[:,1:].copy()
        tmp=Y.reshape(n*D,k+1)
        S=C-R.T@tmp
        T=np.diag(sys.ridge)+S[:,1:]
        b=np.linalg.solve(T,S[:,0])
        E=tmp[:,1:].copy()
        F=(tmp[:,0]-E@b).reshape(n,D)
        z=project(sys.node,sys.X,H,b,F)
        if learn:
            trace.append((s,z,F,P,W,R,E,T))
        s=z
    return b,F,trace

def vjp(sys,H,a,w,q,t,trace,db,df):
    gw=np.zeros_like(w)
    ga=np.zeros_like(a)
    dq=np.zeros_like(q)
    dt=np.zeros_like(t)
    dH=np.zeros_like(H)
    zero=np.zeros_like(df)
    for i in range(len(trace)-1,-1,-1):
        s,z,F,P,W,R,E,T=trace[i]
        V=adjoint(sys.up,q,t,P,W,df).ravel()
        u=np.linalg.solve(T,db-R.T@V)
        V=(V-E@u).reshape(F.shape)
        b=project(sys.node,sys.X,H,u,V)
        prev=trace[i-1][2] if i>0 else zero
        db,df=propagate(sys.node,sys.X,H,s,z,prev,F,b,V,a,w,sys.y,sys.floor,gw,ga,dH)
        penalty(sys.up,q,t,F,V,dq,dt)
    return ga,gw,dH,dq,dt

@njit(cache=True)
def emit(indices,X,index,area,left,right,b,F,phi,rho):
    pred=np.zeros((3,phi.shape[1]),np.float32)
    pred[0,:]=-5.
    h=phi.shape[0]
    sin=np.sqrt(1.-rho*rho)
    for j in range(len(indices)):
        p=indices[j]
        k=index[p]
        z=p//area
        base=0.
        for i in range(len(b)):
            base+=X[j,i]*b[i]
        pred[0,p]=base
        u=0.
        v=0.
        for i in range(h):
            u+=F[k,i]*phi[i,p]
            v+=F[k,i+h]*phi[i,p]
        pred[1,p]=u*left[z]
        pred[2,p]=(u*rho+v*sin)*right[z]
    return pred

@njit(cache=True)
def gather(indices,X,index,area,left,right,g,F,phi,rho):
    db=np.zeros(X.shape[1])
    df=np.zeros_like(F)
    angle=np.zeros_like(phi)
    h=phi.shape[0]
    sin=np.sqrt(1.-rho*rho)
    for i in range(len(indices)):
        p=indices[i]
        k=index[p]
        z=p//area
        for j in range(len(db)):
            db[j]+=X[i,j]*g[0,p]
        a=g[1,p]*left[z]+g[2,p]*right[z]*rho
        b=g[2,p]*right[z]*sin
        for j in range(h):
            df[k,j]+=a*phi[j,p]
            df[k,h+j]+=b*phi[j,p]
            angle[j,p]+=a*F[k,j]+b*F[k,h+j]
    return db,df,angle

class Op(Lattice):
    def output(self,U,params,learn):
        a,w=U[:2].reshape(2,-1)[:,self.points]
        phi=U[2:].reshape(len(U)-2,-1)
        rho=self.fit.rho
        sel=self.fit.side.astype(bool)
        rot=np.stack([np.where(sel,rho,1.),np.where(sel,np.sqrt(1.-rho*rho),0.)],1)
        H=(rot[:,:,None]*phi[:,self.points].T[:,None,:]).reshape(len(a),2*len(phi))
        q,t=law(self.stop/self.resolution,self.fit.up,*params)
        b,F,tape=fit(self.fit,H,a,w,q,t,learn)
        self.data=(phi,rot,F,(H,a,w,q,t,tape))
        return emit(*self.query,b,F,phi,rho).reshape(3,*self.shape)

    def pull(self,g,params):
        phi,rot,F,args=self.data
        db,df,dphi=gather(*self.query,g.reshape(3,-1),F,phi,self.fit.rho)
        da,dw,dH,dq,dt=vjp(self.fit,*args,db,df)
        grad=np.zeros((2+len(phi),phi.shape[1]))
        grad[0,self.points]=da
        grad[1,self.points]=dw
        for k in range(2):
            dphi[:,self.points]+=dH[:,k*len(phi):(k+1)*len(phi)].T*rot[:,k]
        grad[2:]=dphi
        q,t=args[3:5]
        r=(dt-2.*params[1]*(self.start/self.resolution)*t*dq)*t
        dg=np.dot(r,np.log(np.maximum(self.start,1)/self.stop))
        ds=np.dot(dq,q)/params[1]
        return grad.reshape(len(grad),*self.shape),np.array([dg,ds])

class Marked(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,hyper,desc,dry,ids,band):
        ctx.dev=x.device
        ctx.ops=[]
        ctx.h=hyper.detach().double().cpu().numpy()
        out=[]
        cpu=[q.detach().float().contiguous().cpu().numpy() for q in [x,desc,dry,ids]]
        learn=ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        for j,(u,d,r,o) in enumerate(zip(*cpu)):
            p=Op(d,r[0],o[0],band)
            ans=p.output(u.astype('f8'),ctx.h[j],learn)
            if learn:ctx.ops.append(p)
            out.append(ans)
        return torch.as_tensor(np.stack(out),device=x.device)
    @staticmethod
    def backward(ctx,g):
        adj=[s.pull(y,h) for s,y,h in zip(ctx.ops,g.detach().float().cpu().numpy(),ctx.h)]
        return *(torch.as_tensor(np.stack(b),device=ctx.dev,dtype=torch.float32) for b in zip(*adj)),None,None,None,None
