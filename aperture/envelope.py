"""Wall and cover fields in the available dry reference.

All balls are open balls on the lattice.  The distance to the nearest
solid is clipped at a declared radius; pitches are nominally isotropic.
The envelope interpolates between two geometric descriptions using
*one* physically feasible centre at a time."""
from __future__ import annotations
import hashlib
from numba import njit
import numpy as np
from scipy.ndimage import distance_transform_edt
from .packets import digest, check, write, read, validated, npz, RUN


CAP=18


STORE=RUN/'bandfill_d8_envelope_01'


@njit(cache=True)
def _cover(squared,cap):
    nz,ny,nx=squared.shape
    lut=np.sqrt(np.arange(cap*cap+1,dtype=np.float64))
    fields=np.zeros((5,nz,ny,nx),np.float32)
    pos=np.flatnonzero(squared.ravel())
    for u in pos:
        iz=u//(nx*ny)
        iy=(u//nx)%ny
        ix=u%nx
        r2=squared[iz,iy,ix]
        d=lut[r2]
        radius=int(lut[r2-1])
        fields[0,iz,iy,ix]=d
        for z in range(max(0,iz-radius),min(nz,iz+radius+1)):
            a=(z-iz)**2
            n=int(lut[r2-1-a])
            for y in range(max(0,iy-n),min(ny,iy+n+1)):
                b=a+(y-iy)**2
                m=int(lut[r2-1-b])
                for x in range(max(0,ix-m),min(nx,ix+m+1)):
                    q=lut[b+(x-ix)**2]
                    if d>fields[1,z,y,x]:
                        fields[1,z,y,x]=d
                    v=d-.5*q
                    if v>fields[2,z,y,x]:
                        fields[2,z,y,x]=v
                    v=d-.8*q
                    if v>fields[3,z,y,x]:
                        fields[3,z,y,x]=v
                    if q+.8<d and d>fields[4,z,y,x]:
                        fields[4,z,y,x]=d
    return fields


def describe(dry,cap=CAP):
    x=dry>=.5
    assert x.ndim==3 and not x.all()
    d=distance_transform_edt(x).clip(max=cap)
    r2=np.rint(d*d).astype('i2')
    fields=_cover(r2,cap)
    assert np.all((fields[1]>0)==x)
    return fields


def cached(d):
    d=np.ascontiguousarray(d,dtype='f2')
    key=hashlib.sha256(memoryview(d).cast('B')).hexdigest()
    code=digest(__file__)
    path=STORE/code[:12]/key
    receipt=path/'meta.json'
    fields=path/'fields.npz'
    if receipt.exists():
        rec=read(receipt)
        check((key,code)==(rec['key'],rec['script']),'Envelope mismatch')
        with np.load(validated(fields,rec['data'])) as f:
            return f['fields']
    path.mkdir(parents=True,exist_ok=True)
    y=describe(d).astype('f2')
    write(receipt,dict(key=key,script=code,cap=CAP,data=npz(fields,fields=y)))
    return y
