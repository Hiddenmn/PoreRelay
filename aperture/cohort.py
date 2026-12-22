"""Both gap lengths, the end bands and the central scoring field."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import map_coordinates
from .align import apply_grid
from .grid import SPEC, WIDTH, CENTRE
from .packets import check


GAPS=(32,16)


BAND=SPEC['observed_planes_per_end']


ZONE=(slice(None),slice(CENTRE,-CENTRE),slice(CENTRE,-CENTRE))


def section_indices(n,g):
    check(n>=g+2*BAND and (n-g)%2==0,'No complete observation context for this gap')
    i=(n-g)//2
    a,b,c=np.arange(i-BAND,i),np.arange(i,i+g),np.arange(i+g,i+g+BAND)
    check(not set(b)&set(np.r_[a,c]),'The input contains a hidden plane')
    return a,b,c


def prior(row,reg,dd):
    """Dry occupancy at the actual coordinates of each reference label; no observed oil needed."""
    data,zs,yx=dd
    M=reg[row['stack']]
    y,x=np.array(row['y']),np.array(row['x'])
    out=[]
    Y,X=np.meshgrid(y,x,indexing='ij')
    for z in row['z']:
        loc=apply_grid(M,np.stack([np.full_like(Y,z),Y,X]))
        u=int(zs.searchsorted(np.floor(loc[0].min())))
        v=int(zs.searchsorted(np.ceil(loc[0].max())))+1
        check(0<=u<v<=len(zs) and zs[u]==int(np.floor(loc[0].min())) and np.all(np.diff(zs[u:v])==1),
              'Do not interpolate through a missing piece of dry data')
        local=loc-np.array([zs[u],*yx])[:,None,None]
        check(min(local[1].min(),local[2].min())>=0 and
              (local[1].max()<data.shape[1]-1 and local[2].max()<data.shape[2]-1),'Dry FOV outside cache')
        out.append(map_coordinates(data[u:v].astype('f4'),local,order=1,mode='nearest'))
    d=np.stack(out)
    check(d.shape==(len(row['z']),WIDTH,WIDTH) and (d.min()>=0 and d.max()<=1),'Out-of-range dry estimate')
    return d.astype('f2')
