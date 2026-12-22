"""Uncropped middle-volume, component and cross-face metrics. All slices in z,y,x."""
from __future__ import annotations
import numpy as np
from scipy import ndimage


def patches(mask,min_size=4):
    lab,n=ndimage.label(mask)
    counts=np.bincount(lab.ravel(),minlength=n+1)
    return np.asarray([np.flatnonzero(lab==i)[0] for i in range(1,n+1) if counts[i]>=min_size],int)


def connections(a,mid,b,ia,ib):
    volume=np.concatenate((a[None],mid,b[None]))
    labels=ndimage.label(volume)[0]
    return labels[0].ravel()[ia,None]==labels[-1].ravel()[None,ib]
