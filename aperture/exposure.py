"""What can actually be seen down an open path from an oil site?

For each site i, take the best minimum aperture on any dry path to a
measured site of type c and divide by the local aperture. This ratio
is also the fraction of prior path variance removable by observing the
entire separator state in an independent-increment component model."""
from __future__ import annotations
import numpy as np
from numba import njit
from .branch import tree


@njit(cache=True)
def _support(parent,height,node,category,k):
    n=len(parent)
    counts=np.zeros((n,k),np.int32)
    for p in range(len(node)):
        j=node[p]
        c=category[p]
        if j>=0 and c>=0:
            counts[j,c]+=1
    a=np.zeros((n,k),np.float32)
    for j in range(n):
        x=parent[j]
        for c in range(k):
            m=counts[j,c]
            if m:
                a[j,c]=height[j]
            if x>=0:
                counts[x,c]+=m
    for j in range(n-1,-1,-1):
        x=parent[j]
        if x>=0:
            for c in range(k):
                if counts[j,c]==0:
                    a[j,c]=a[x,c]
    result=np.zeros((k,len(node)),np.float32)
    for p in range(len(node)):
        j=node[p]
        if j>=0:
            r=1./height[j]
            for c in range(k):
                result[c,p]=a[j,c]*r
    return result


def levels(fields):
    return np.rint(1.5*(fields[1].astype('f4')+fields[4])).astype('i2')


def ratio(t,marks,k):
    assert marks.shape==t.node.shape and marks.min()>=-1 and marks.max()<k
    return _support(t.parent,t.level,t.node.ravel(),marks.ravel(),k).reshape((k,*marks.shape))


def observe(fields,ids,b,directions=True):
    """Oil, other valid, and unknown categories on the dry lattice."""
    assert not ids[b:-b].any()
    tags=np.where(ids==0,-1,(ids<3).astype('i1'))
    k=2
    if directions:
        tags[-b:]+=2*(tags[-b:]>=0)
        k=4
    return ratio(tree(levels(fields)),tags,k)
