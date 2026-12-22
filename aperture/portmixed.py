"""Joint, two-face, conditional logistic fill on a dry superlevel forest.

In one quadratic update the same two passes through the forest act on the
natural score and every column of the fixed-effect cross block. Eliminating
the fixed effects *after* that solve prevents fitting a bulk oil trend twice.
No covariance matrix over the measured or missing voxels is constructed."""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def factor(up,scale,rho,q):
    """Apply (H' W H + Q)^-1 to score and all design cross products.
    q stores diagonal observation precisions (2), then paired scores.
    Return marginal block covariances at fixed global coefficients too.
    """
    n=len(up)
    precision=np.zeros((n,3))
    aux=np.empty((n,4))
    diag=np.empty((n,3))
    t=q.shape[1]//2-1
    Y=np.zeros((n,2*t))
    for j in range(n):
        p=up[j]
        u=1./(scale[j]*(1.-rho*rho))
        l=u+q[j,0]+precision[j,0]
        r=u+q[j,1]+precision[j,1]
        s=-u*rho+precision[j,2]
        de=l*r-s*s
        m=r/de
        v=l/de
        b=-s/de
        diag[j,0],diag[j,1],diag[j,2]=m,v,b
        a=u*(m-rho*b)
        d=u*(v-rho*b)
        f=u*(b-rho*m)
        g=u*(b-rho*v)
        aux[j,0],aux[j,1],aux[j,2],aux[j,3]=a,d,f,g
        if p>=0:
            precision[p,0]+=u*(1.-a+rho*g)
            precision[p,1]+=u*(1.-d+rho*f)
            precision[p,2]+=u*(-rho-f+rho*d)
        for k in range(0,t*2,2):
            i=Y[j,k]+q[j,2+k]
            h=Y[j,k+1]+q[j,3+k]
            Y[j,k]=m*i+b*h
            Y[j,k+1]=b*i+v*h
            if p>=0:
                Y[p,k]+=a*i+g*h
                Y[p,k+1]+=f*i+d*h
    for j in range(n-1,-1,-1):
        p=up[j]
        if p<0:
            continue
        a,d,f,g=aux[j,0],aux[j,1],aux[j,2],aux[j,3]
        m,v,b=diag[p,0],diag[p,1],diag[p,2]
        diag[j,0]+=a*a*m+f*f*v+2*a*f*b
        diag[j,1]+=g*g*m+d*d*v+2*g*d*b
        diag[j,2]+=a*g*m+f*d*v+(a*d+f*g)*b
        for k in range(0,t*2,2):
            Y[j,k]+=a*Y[p,k]+f*Y[p,k+1]
            Y[j,k+1]+=g*Y[p,k]+d*Y[p,k+1]
    return Y,diag


@njit(cache=True)
def schur(A,q,Y,ridge):
    k=len(A)
    S=A.copy()
    for i in range(len(q)):
        for l in range(k):
            left=q[i,l*2+4]
            right=q[i,l*2+5]
            for j in range(k+1):
                S[l,j]-=left*Y[i,j*2]+right*Y[i,j*2+1]
    for i in range(k):
        S[i,i+1]+=ridge[i]
    return S


@njit(cache=True)
def backfit(Y,beta):
    val=Y[:,0:2].copy()
    for j in range(len(Y)):
        for i in range(len(beta)):
            val[j,0]-=beta[i]*Y[j,2*i+2]
            val[j,1]-=beta[i]*Y[j,2*i+3]
    return val


@njit(cache=True)
def _design(d,R,i,a,m,mode):
    # Dimensionless covariates, computed from the dry image only.
    n=len(d)
    k=5
    if mode==1:
        k=2
    if mode==2:
        k=4
    X=np.zeros((n,k))
    for j in range(n):
        X[j,0]=1.
        X[j,1]=np.log(max(R[j],.5)/5.)
        if k>2:
            X[j,2]=np.log(max(i[j],.5)/5.)
            X[j,3]=np.log(max(d[j],.5)/2.)
        if k>4:
            X[j,4]=(m[j]-.5)
    return X


def design(desc,dry,index,mode):
    # Compact rows on supported observed sites.
    d,R,a,_,i=desc
    return _design(d.ravel()[index],R.ravel()[index],i.ravel()[index],a.ravel()[index],dry.ravel()[index],mode)
