"""Lattice-to-tree maps for an end-conditioned, two-coordinate oil layer.

A constant-size regression and a pair of offsets for each superlevel
component are *activations*. Only the networks producing unary scores,
band reliability and the increment law are optimized by the optimizer."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numba import njit
from .branch import tree
from .bridgeforest import coeff
from .portmixed import design
from .forestgrad import Joint


@njit(cache=True)
def _scatter(indices,X,index,area,left,right,beta,U,tot):
    out=np.zeros((3,tot),np.float32)
    out[0,:]=-5.
    for i in range(len(indices)):
        p=indices[i]
        r=0.
        for j in range(len(beta)):
            r+=X[i,j]*beta[j]
        out[0,p]=r
        out[1,p]=left[p//area]*U[index[p],0]
        out[2,p]=right[p//area]*U[index[p],1]
    return out


@njit(cache=True)
def _gather(indices,X,index,area,left,right,n,v):
    beta=np.zeros(X.shape[1])
    U=np.zeros((n,2))
    for i in range(len(indices)):
        p=indices[i]
        for j in range(len(beta)):
            beta[j]+=v[0,p]*X[i,j]
        U[index[p],0]+=v[1,p]*left[p//area]
        U[index[p],1]+=v[2,p]*right[p//area]
    return beta,U


@dataclass
class Lattice:
    desc: np.ndarray
    dry: np.ndarray
    observed: np.ndarray
    band: int
    length: float=100.
    resolution: float=3.
    mode: str='full'
    iterations: int=5
    floor: float=.01

    def __post_init__(self):
        b=self.band
        dry=self.dry
        ids=self.observed
        assert dry.shape==ids.shape and not ids[b:-b].any()
        d,R,a,l,I=self.desc
        # Integer superlevel indices. Non-pore nodes have no state.
        guide={'outer':R,'inner':I,'clear':d,'uniform':(d>0).astype('f4'),
               'noheight':(d>0).astype('f4')*4.}.get(self.mode,.5*(R+I))
        T=tree(np.rint(guide*self.resolution).astype('i2'))
        rho,left,right=coeff(len(d),b,self.length)
        area=d.shape[1]*d.shape[2]
        idx=T.node.ravel()
        active=np.flatnonzero(idx>=0)
        X=design(self.desc,dry,active,1 if self.mode=='single' else 0)
        which=ids.ravel()[active]>0
        points=active[which]
        k=X.shape[-1]
        self.fit=Joint(T.parent,idx[points],(points>=b*area).astype('i4'),X[which],
                       (ids.ravel()[points]>=3).astype('f8'),rho,np.full(k,2.),self.iterations,self.floor)
        self.points=points
        self.query=(active,X,idx,area,left,right)
        self.n=len(T)
        self.stop=T.level.astype('i4')
        self.start=self.stop-T.span.astype('i4')
        self.shape=dry.shape

    def run(self,a,w,s,record):
        length=np.r_[0.,np.cumsum(s)]
        q=length[self.stop]-length[self.start]
        values=(a.ravel()[self.points],w.ravel()[self.points],q)
        b,u,tape=self.fit.forward(*values,record=record)
        out=_scatter(*self.query,b,u,a.size)
        self.save=(*values,tape)
        return out.reshape((3,*self.shape))

    def backward(self,v,n):
        assert v.shape==(3,*self.shape)
        db,df=_gather(*self.query,self.n,v.reshape((3,-1)))
        da,dw,dq=self.fit.backward(*self.save,db,df)
        dx=np.zeros((2,*self.shape))
        dx[0].ravel()[self.points]=da
        dx[1].ravel()[self.points]=dw
        j=np.bincount(self.stop,weights=dq,minlength=n+1)-np.bincount(self.start,weights=dq,minlength=n+1)
        ds=np.cumsum(j[:0:-1])[::-1].copy()
        return dx,ds
