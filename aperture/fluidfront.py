"""Nearest visible phase through a dry-pore gap.

Distance is measured *within the missing interval* after the first,
axial edge from a visible measurement. A route cannot use observed
planes as a shortcut. Unreachable or solid sites have infinite distance."""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _front(pore,a,b):
    n,h,w=pore.shape
    plane=h*w
    size=pore.size
    space=pore.ravel()
    dist=np.full(size,np.inf,dtype=np.float32)
    q=np.empty(size,dtype=np.int32)
    end=0
    for face in range(2):
        start=(n-1)*plane*face
        f=a.ravel() if face==0 else b.ravel()
        for k in range(plane):
            i=k+start
            if f[k] and space[i] and dist[i]>1.:
                dist[i]=1.
                q[end]=i
                end+=1
    beg=0
    while beg<end:
        i=q[beg]
        beg+=1
        d=dist[i]+1.
        for k in range(6):
            if k==0:
                if i%w==0:
                    continue
                j=i-1
            elif k==1:
                if i%w==w-1:
                    continue
                j=i+1
            elif k==2:
                if i%plane<w:
                    continue
                j=i-w
            elif k==3:
                if i%plane>=plane-w:
                    continue
                j=i+w
            elif k==4:
                if i<plane:
                    continue
                j=i-plane
            else:
                if i>=size-plane:
                    continue
                j=i+plane
            if space[j] and dist[j]>d:
                dist[j]=d
                q[end]=j
                end+=1
    return dist.reshape((n,h,w))


def distances(pore,low,high):
    assert pore.ndim==3 and pore.shape[1:]==low.shape==high.shape
    pore=np.ascontiguousarray(pore,dtype=bool)
    v=[]
    for a,b in ((low>=3,high>=3),(low==2,high==2)):
        v.append(_front(pore,np.ascontiguousarray(a),np.ascontiguousarray(b)))
    return np.stack(v)
