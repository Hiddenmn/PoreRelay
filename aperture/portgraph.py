"""Exact 6-neighbour path margins for measured ports on two end faces.

Ports are 4-connected 2-D oil components with at least four pixels. Smaller
components remain part of the fixed face, but are not query endpoints. The
sweep inserts a voxel, not an edge. Ties are broken by flat index; they
change the selected subgradient, never the value at any level set."""
from __future__ import annotations
from dataclasses import dataclass
from numba import njit
import numpy as np
from scipy import ndimage


@njit(cache=True)
def _root(par,a):
    while par[a]!=a:
        par[a]=par[par[a]]
        a=par[a]
    return a


@njit(cache=True)
def _activate(par,size,first,last,chain,cut,u,nplane,ncols,area,crit):
    """A component carries a linked list of signed port IDs (left then right)."""
    par[u]=u
    size[u]=1
    for k in range(6):
        if k==0:
            if u%ncols==0:
                continue
            v=u-1
        elif k==1:
            if u%ncols==ncols-1:
                continue
            v=u+1
        elif k==2:
            if u%nplane<ncols:
                continue
            v=u-ncols
        elif k==3:
            if u%nplane>=nplane-ncols:
                continue
            v=u+ncols
        elif k==4:
            if u<nplane:
                continue
            v=u-nplane
        else:
            if u>=area-nplane:
                continue
            v=u+nplane
        if par[v]<0:
            continue
        a=_root(par,u)
        b=_root(par,v)
        if a==b:
            continue
        if size[b]>size[a]:
            a,b=b,a
        par[b]=a
        size[a]+=size[b]
        if first[b]==-1:
            continue
        if first[a]<0:
            first[a]=first[b]
        else:
            na=len(cut)
            i=first[a]
            while i!=-1:
                j=first[b]
                while j!=-1:
                    if i<na and j>=na:
                        cut[i,j-na]=crit
                    elif i>=na and j<na:
                        cut[j,i-na]=crit
                    j=chain[j]
                i=chain[i]
            chain[last[a]]=first[b]
        last[a]=last[b]


@njit(cache=True)
def _sweep(nplane,ncols,area,faces,ports,nlow,prior,order):
    par=np.full(area,-1,np.int32)
    size=np.empty(area,np.int32)
    first=np.full(area,-1,np.int32)
    last=np.full(area,-1,np.int32)
    chain=np.full(len(ports),-1,np.int32)
    cut=np.full((nlow,len(ports)-nlow),-1,np.int32)
    if nlow==0 or nlow==len(ports):
        return cut
    for i,u in enumerate(ports):
        first[u]=i
        last[u]=i
    for u in faces:
        _activate(par,size,first,last,chain,cut,u,nplane,ncols,area,-2)
    for j in prior:
        _activate(par,size,first,last,chain,cut,j+nplane,nplane,ncols,area,-2)
    for j in order:
        _activate(par,size,first,last,chain,cut,j+nplane,nplane,ncols,area,j)
    return cut


def terminals(mask,minimum):
    labels,n=ndimage.label(mask)
    r=labels.ravel()
    counts=np.bincount(r,minlength=n+1)
    ids=np.flatnonzero(counts[1:]>=minimum)+1
    first=np.full(n+1,r.size,dtype=np.int64)
    coords=np.flatnonzero(r)
    np.minimum.at(first,r[coords],coords)
    return first[ids]


def ints(v):
    return np.ascontiguousarray(v,dtype=np.int32)


def ordered(a,mask):
    indices=np.flatnonzero(mask)
    return ints(indices[np.argsort(-a[indices],kind='stable')])


@dataclass
class Cuts:
    # Indices >=0 are into the interior only. -1 = censored, -2 = pre-connected.
    witness: np.ndarray
    shortcut: np.ndarray

    @property
    def linked(self):
        return self.witness>=0

    def gather(self,a):
        positive=self.witness[self.linked]
        negative=self.shortcut[self.shortcut>=0]
        return a.ravel()[positive],a.ravel()[negative]


class PortGraph:
    def __init__(self,lo,hi,gap,minimum=4):
        assert lo.ndim==2 and hi.shape==lo.shape and gap>0 and minimum>0
        self.shape=(gap,*lo.shape)
        self.area=lo.size*(gap+2)
        assert self.area<2**31
        a,b=terminals(lo,minimum),terminals(hi,minimum)
        f=(gap+1)*lo.size
        self.ab=(a,b)
        self.ports=ints(np.concatenate((a,b+f)))
        self.faces=ints(np.concatenate((np.flatnonzero(lo),np.flatnonzero(hi)+f)))
        self.static=(lo.size,lo.shape[-1],self.area,self.faces,self.ports,len(a))

    def contacts(self,score,bottom=-np.inf):
        """Threshold at which an unconstrained prediction first connects each pair."""
        assert score.shape==self.shape and score.dtype.kind=='f'
        q=score.ravel()
        return _sweep(*self.static,ints([]),ordered(q,q>=bottom))

    def cuts(self,score,oil,bottom=-np.inf):
        """The two constrained sweeps. Only the negative pass may be censored."""
        assert score.shape==oil.shape==self.shape and score.dtype.kind=='f' and oil.dtype==bool
        s,y=score.ravel(),oil.ravel()
        z=ordered(s,y)
        a=_sweep(*self.static,ints([]),z)
        b=_sweep(*self.static,z,ordered(s,(~y)&(s>=bottom)))
        assert np.array_equal(a>=0,b==-2)
        return Cuts(a,b)


def levels(score,ids):
    """An array of levels indexed by port, with censoring as -inf."""
    return np.where(ids>=0,score.ravel()[ids.clip(min=0)],np.where(ids==-2,np.inf,-np.inf))
