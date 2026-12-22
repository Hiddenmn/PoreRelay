"""Signed-distance interpolation and volume-matched readout."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from .packets import check
from .d8data import ZONE, BAND


def signed_plane(a):
    if not a.any():
        return np.full(a.shape,-np.hypot(*a.shape))
    if a.all():
        return np.full(a.shape,np.hypot(*a.shape))
    return ndi.distance_transform_edt(a)-ndi.distance_transform_edt(~a)


def weights(g):
    return np.arange(g,0,-1,dtype='f4')[:,None,None]/(g+1)


def contour_field(x):
    a=x.low[0,0,-1].cpu().numpy()>=3
    b=x.high[0,0,0].cpu().numpy()>=3
    w=weights(x.gap)
    dist=(w*signed_plane(a)+(1-w)*signed_plane(b)).astype('f4')
    return expit(dist)


def vox(x):
    return x[0,0].float().cpu().numpy()


def budget(x,prior=None):
    """Estimated oil count per analysis layer. Uses only visible measurements and dry context."""
    a,b=vox(x.low)>=3,vox(x.high)>=3
    d=vox(x.dry)
    z=ZONE[1:]
    def ratio(mask,dry):
        return np.count_nonzero(mask[ZONE])/max(1.,dry[ZONE].sum(dtype='f8'))
    w=weights(x.gap).ravel()
    estimates=w*ratio(a,d[:BAND])+(1-w)*ratio(b,d[-BAND:])
    size=d[BAND:-BAND][ZONE].sum((1,2),dtype='f8')
    n=estimates*size
    if prior is not None:
        n=prior[ZONE].sum((1,2),dtype='f8')
    return np.clip(np.rint(n).astype('i8'),0,np.prod(d[0][z].shape))


def by_mass(score,k):
    mask=np.zeros_like(score,dtype=bool,order='C')
    check(score.shape==mask.shape and len(k)==len(score),'Layer count.')
    for i,n in enumerate(k):
        if n==0:
            continue
        flat=score[i].ravel()
        v=np.partition(flat,len(flat)-n)[len(flat)-n]
        above=flat>v
        above[np.flatnonzero(flat==v)[:n-above.sum()]]=True
        mask[i]=above.reshape(score[i].shape)
    check(np.array_equal(mask.sum((1,2)),k),'Quota error')
    return mask
